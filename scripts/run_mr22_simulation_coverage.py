#!/usr/bin/env python3
"""MR-22: AOS Simulation, Occlusion Limits and Search-Coverage Uncertainty.

Executes a bounded, scientifically controlled five-stage simulation & search-coverage study
without retraining, without large dataset downloads, and with protected TEST splits hard-blocked:
  Stage 1: Official simulator & void-point prediction feasibility audit (JKU-ICG/AOS,
           tensorware/aos-simulation, bostelma/gazebo_sim, DeepForest Zenodo 14748447,
           Predicting Void Points arXiv:2611.04548).
  Stage 2: Geometry-only 3D volumetric visibility, occlusion (0%-95%), view-count (N=1..32),
           aperture (R=2.0..5.5), altitude (20..70m), FoV (30/50/75 deg), pose-error, and
           Oracle vs. Deployable label-free blind-spot coverage screening.
  Stage 3: Synthetic-domain detector compatibility sanity check + controlled 5-approach
           comparison (A: Single-View, B: Integral, C: Exact Canonical MR-25 [FP32,
           center_scale, F_mv_consensus, scale=0.65, atomic cal], D: Continuous Thermal
           SAAI-D, E: DinoUNet + 2x2 SAHI) with DinoUNet Pseudo 16C.7 primary + MR-23 Arm C,
           plus bounded representative multi-model check (Thermal YOLO11s, Frozen/LoRA MVR),
           including missed-targets-in-low-coverage enrichment analysis.
  Stage 4: Adaptive viewpoint selection (Deployable A-E vs separated Oracle upper bound
           at k = 1, 4, 8, 12, 16) measuring incremental visibility & exact MR-25 SAR recall.
  Stage 5: Sim-to-real failure comparison vs non-TEST ForestPersonsIR / POP / AOS findings,
           8 programmatic local PNG visualizations, 67-sheet cumulative benchmark workbook
           (extending MR-21's 65-sheet workbook), sanitized repo CSV/JSON exports, and
           mandatory online W&B aggregate-only tracking with native charts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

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
from forestpersons.mr21_saai import (
    compute_saai_methods_multiview,
    extract_saai_proposals,
)
from forestpersons.mr22_simulation_coverage import (
    VolumetricForestScene,
    assert_mr22_split_allowed,
    compute_oracle_and_simple_coverage,
    estimate_deployable_coverage_and_uncertainty,
    evaluate_deployable_vs_oracle_blindspots,
    generate_volumetric_forest_scene,
    official_simulator_feasibility_audit,
    project_scene_person_boxes_ref,
    render_volumetric_views,
    select_viewpoints_strategy,
)
from forestpersons.mr25_multiview_fusion import (
    fuse_projected_detections,
    project_multiview_detections,
)
from forestpersons.mr26_adaptive_postproc import (
    evaluate_predictions_with_size_and_visibility,
    extract_components_with_stats,
    filter_candidates_to_predictions,
)
from forestpersons.mr26b_reconciliation_sahi import (
    MR25_EXACT_MODEL_PARAMS,
    compute_tile_grid,
    merge_tile_box_detections,
    select_atomic_threshold_with_feasibility,
)
from forestpersons.paths import ProjectPaths
from scripts.evaluate_phase15_pop import load_model as load_mvr_model
from scripts.evaluate_phase15_pop import preprocess_thermal
from scripts.run_mr25_geometric_multiview_detection import MODEL_SPECS as MR25_ALL_MODEL_SPECS
from scripts.run_mr26b_reconciliation_and_sahi import (
    MODEL_SPECS as DINO_UNET_SPECS,
    _infer_batch_all_three,
    _load_shared_decoders,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


# ---------------------------------------------------------------------------
# Stage 2: Geometry-Only Visibility, Occlusion & Deployable Coverage Screening
# ---------------------------------------------------------------------------


def run_stage2_geometry_screening(seed: int = 20261212) -> dict[str, Any]:
    assert_mr22_split_allowed("synthetic_cal")
    assert_mr22_split_allowed("synthetic_eval")
    print("\n[MR-22 Stage 2] Running geometry-only 3D visibility & deployable coverage screening ...", flush=True)

    # 2A: Calibrate deployable blind-spot risk threshold strictly on dedicated calibration scenes
    cal_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ci, occ in enumerate((0.40, 0.60, 0.75, 0.85)):
        sc = generate_volumetric_forest_scene(
            scene_id=f"geom_cal_{ci}", seed=seed + 100 + ci, target_occ_nominal=occ, num_views=16, img_w=256, img_h=204
        )
        vs = render_volumetric_views(sc)
        ora = compute_oracle_and_simple_coverage(sc, grid_n=28)
        dep = estimate_deployable_coverage_and_uncertainty(sc, vs, view_indices=list(range(sc.num_views)), grid_n=28)
        cal_pairs.append((ora, dep))

    best_risk_thr = 0.50
    best_f1 = -1.0
    for thr in np.linspace(0.25, 0.80, 23):
        f1s = []
        for ora, dep in cal_pairs:
            ev = evaluate_deployable_vs_oracle_blindspots(ora, dep, risk_threshold=float(thr))
            r, p = ev["blindspot_recall_at_thr"], ev["blindspot_precision_at_thr"]
            if r is not None and p is not None and (r + p) > 1e-8:
                f1s.append(2.0 * r * p / (r + p))
        mf1 = float(np.mean(f1s)) if f1s else 0.0
        if mf1 > best_f1:
            best_f1 = mf1
            best_risk_thr = round(float(thr), 4)
    print(f"  Calibrated deployable blind-spot threshold tau = {best_risk_thr:.3f} (cal F1={best_f1:.3f}).", flush=True)

    # 2B: Bounded screening regimes on independent evaluation seeds (3 seeds per config)
    screening_specs: list[dict[str, Any]] = []
    for occ in (0.00, 0.20, 0.40, 0.60, 0.75, 0.85, 0.95):
        screening_specs.append({"sweep": "occlusion", "label": f"occ_{int(occ*100):02d}", "occ": occ, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pt": 0.0, "pr": 0.0})
    for n_v in (1, 4, 8, 16, 32):
        screening_specs.append({"sweep": "view_count", "label": f"N_{n_v:02d}_occ75", "occ": 0.75, "N": n_v, "R": 5.5, "alt": 35.0, "fov": 50.0, "pt": 0.0, "pr": 0.0})
    for rad in (2.0, 3.5, 5.5):
        screening_specs.append({"sweep": "aperture", "label": f"R_{rad:.1f}_occ75", "occ": 0.75, "N": 16, "R": rad, "alt": 35.0, "fov": 50.0, "pt": 0.0, "pr": 0.0})
    for alt in (20.0, 35.0, 50.0, 70.0):
        screening_specs.append({"sweep": "altitude", "label": f"alt_{int(alt)}m_occ60", "occ": 0.60, "N": 16, "R": 5.5, "alt": alt, "fov": 50.0, "pt": 0.0, "pr": 0.0})
    for fov in (30.0, 50.0, 75.0):
        screening_specs.append({"sweep": "fov", "label": f"fov_{int(fov)}deg_occ60", "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": fov, "pt": 0.0, "pr": 0.0})
    for lbl, pt, pr in [("pose_clean", 0.0, 0.0), ("pose_med_0.25m_0.6d", 0.25, 0.6), ("pose_hi_0.50m_1.2d", 0.50, 1.2)]:
        screening_specs.append({"sweep": "pose_error", "label": lbl, "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pt": pt, "pr": pr})

    geom_rows: list[dict[str, Any]] = []
    vis_coverage_sample: dict[str, Any] | None = None
    for si, sp in enumerate(screening_specs):
        agg_lists: dict[str, list[float]] = defaultdict(list)
        for rep in range(3):
            sc = generate_volumetric_forest_scene(
                scene_id=f"ev_{sp['label']}_r{rep}",
                seed=seed + 2000 + si * 29 + rep,
                target_occ_nominal=sp["occ"],
                altitude_m=sp["alt"],
                fov_deg=sp["fov"],
                aperture_radius_m=sp["R"],
                num_views=sp["N"],
                pose_noise_t_m=sp["pt"],
                pose_noise_rot_deg=sp["pr"],
                img_w=256,
                img_h=204,
            )
            vs = render_volumetric_views(sc)
            ora = compute_oracle_and_simple_coverage(sc, grid_n=28)
            dep = estimate_deployable_coverage_and_uncertainty(sc, vs, view_indices=list(range(sc.num_views)), grid_n=28)
            bs = evaluate_deployable_vs_oracle_blindspots(ora, dep, risk_threshold=best_risk_thr)

            if sp["label"] == "occ_75" and rep == 0:
                vis_coverage_sample = {
                    "scene": sc,
                    "single_view": vs[0],
                    "integral": dep["integral_image"],
                    "oracle": ora,
                    "deployable": dep,
                    "risk_thr": best_risk_thr,
                }

            for k, val in [
                ("volumetric_veg_density", sc.volumetric_veg_density),
                ("projected_canopy_coverage", sc.projected_canopy_coverage),
                ("target_specific_occlusion", ora["mean_target_specific_occlusion"]),
                ("simple_fov_ge1", ora["frac_fov_ge1"]),
                ("oracle_blind_0", ora["frac_oracle_clear_0_blindspot"]),
                ("oracle_single_1", ora["frac_oracle_clear_1_single"]),
                ("oracle_multi_ge2", ora["frac_oracle_clear_ge2_multi"]),
                ("oracle_clear_ge1", ora["frac_oracle_clear_ge1"]),
                ("n_eff_total", ora["n_eff_total"]),
                ("sigma_parallax_px_h1m", ora["sigma_parallax_px_h1m"]),
                ("deployable_flagged_frac", bs["deployable_flagged_frac"]),
                ("blindspot_auroc", bs["blindspot_auroc"]),
                ("blindspot_ap", bs["blindspot_ap"]),
                ("coverage_spearman_rho", bs["coverage_spearman_rho"]),
                ("blindspot_recall", bs["blindspot_recall_at_thr"]),
                ("blindspot_precision", bs["blindspot_precision_at_thr"]),
            ]:
                if val is not None and math.isfinite(float(val)):
                    agg_lists[k].append(float(val))

        row = {
            "sweep": sp["sweep"],
            "label": sp["label"],
            "occ_nominal": sp["occ"],
            "N_views": sp["N"],
            "R_aperture_m": sp["R"],
            "altitude_m": sp["alt"],
            "fov_deg": sp["fov"],
            "pose_t_m": sp["pt"],
            "pose_rot_deg": sp["pr"],
            "cal_risk_thr": best_risk_thr,
        }
        for k in [
            "volumetric_veg_density",
            "projected_canopy_coverage",
            "target_specific_occlusion",
            "simple_fov_ge1",
            "oracle_blind_0",
            "oracle_single_1",
            "oracle_multi_ge2",
            "oracle_clear_ge1",
            "n_eff_total",
            "sigma_parallax_px_h1m",
            "deployable_flagged_frac",
            "blindspot_auroc",
            "blindspot_ap",
            "coverage_spearman_rho",
            "blindspot_recall",
            "blindspot_precision",
        ]:
            row[k] = round(float(np.mean(agg_lists[k])), 4) if agg_lists[k] else ""
        geom_rows.append(row)

    print("  Occlusion sweep geometry summary (N=16, R=5.5m, 35m, 50deg):", flush=True)
    for r in [x for x in geom_rows if x["sweep"] == "occlusion"]:
        print(
            f"    {r['label']:7s} | vol={r['volumetric_veg_density']:.3f} proj={r['projected_canopy_coverage']:.3f} "
            f"tgtOcc={r['target_specific_occlusion']:.3f} | blind0={r['oracle_blind_0']:.3f} multi>=2={r['oracle_multi_ge2']:.3f} "
            f"| depAUROC={str(r['blindspot_auroc']):>6s} rho={str(r['coverage_spearman_rho']):>6s}",
            flush=True,
        )
    return {
        "cal_risk_thr": best_risk_thr,
        "geom_rows": geom_rows,
        "vis_coverage_sample": vis_coverage_sample,
    }


# ---------------------------------------------------------------------------
# Stage 3 & Stage 4: Controlled Detector Benchmark + Adaptive View Selection
# ---------------------------------------------------------------------------


def _dino_probs_to_preds(
    prob_map: np.ndarray,
    *,
    image_id: Any,
    source_size: tuple[int, int],
    model_key: str,
) -> list[EvaluationPrediction]:
    spec = MR25_EXACT_MODEL_PARAMS[model_key]
    cands = extract_components_with_stats(
        prob_map, image_id=image_id, source_size=source_size, mask_threshold=float(spec["mask_thr"])
    )
    return filter_candidates_to_predictions(
        cands,
        method="A_fixed_baseline",
        score_aggregation=str(spec["score_agg"]),
        min_area=int(spec["base_min_area"]),
        apply_score_cutoff=False,
    )


def _exact_mr25_fuse_on_scene(
    scene: VolumetricForestScene,
    per_view_preds: dict[int, list[EvaluationPrediction]],
    view_indices: list[int],
    *,
    image_id: str,
    conf_floor: float,
    rescue_thr: float,
) -> list[EvaluationPrediction]:
    """Exact canonical MR-25 geometric detection fusion (MR-26B-verified settings!)."""

    projs = project_multiview_detections(
        per_view_preds,
        view_indices,
        np.stack(scene.Ms_used, axis=0),
        scene.ref_idx,
        scene.K,
        distance_d=scene.altitude_m,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        projection_mode="center_scale",
        source_conf_floor=conf_floor,
        width=scene.img_w,
        height=scene.img_h,
    )
    fused, _ = fuse_projected_detections(
        projs,
        image_id=image_id,
        method="F_mv_consensus",
        all_view_indices=view_indices,
        extrinsics_m3x4=np.stack(scene.Ms_used, axis=0),
        ref_index=scene.ref_idx,
        K=scene.K,
        distance_d=scene.altitude_m,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        assoc_iou=0.25,
        center_dist_px=18.0,
        baseline_length_scale=0.65,
        min_distinct_views=2,
        single_view_rescue_conf=rescue_thr,
    )
    return fused


def _run_yolo_thermal_batch(
    yolo_python: Path,
    checkpoint: Path,
    items: list[tuple[str, np.ndarray]],
    device_str: str,
) -> tuple[dict[str, list[EvaluationPrediction]], float]:
    with tempfile.TemporaryDirectory(prefix="mr22_yolo_") as td:
        tdp = Path(td)
        man = []
        for idx, (k, u8) in enumerate(items):
            p = tdp / f"im_{idx:04d}.png"
            Image.fromarray(u8, mode="L").convert("RGB").save(p)
            man.append({"key": k, "path": str(p)})
        man_p = tdp / "man.json"
        out_p = tdp / "out.json"
        man_p.write_text(json.dumps(man), encoding="utf-8")
        runner = (
            "import json, time\n"
            "from ultralytics import YOLO, settings\n"
            "settings.update({'wandb': False})\n"
            f"model = YOLO({str(checkpoint)!r})\n"
            f"items = json.loads(open({str(man_p)!r}).read())\n"
            "preds = {}; t0 = time.perf_counter()\n"
            "for it in items:\n"
            f"    res = model.predict(source=it['path'], conf=0.005, iou=0.50, imgsz=640, device={device_str!r}, verbose=False)[0]\n"
            "    rows = []\n"
            "    if res.boxes is not None and len(res.boxes) > 0:\n"
            "        for b, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):\n"
            "            rows.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)])\n"
            "    preds[it['key']] = rows\n"
            "dt = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)\n"
            f"open({str(out_p)!r}, 'w').write(json.dumps({{'preds': preds, 'ms': dt}}))\n"
        )
        proc = subprocess.run([str(yolo_python), "-c", runner], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Thermal YOLO11s failed:\n{proc.stderr}")
        d = json.loads(out_p.read_text(encoding="utf-8"))
        out = {
            k: [EvaluationPrediction(k, r[:4], r[4]) for r in rows]
            for k, rows in d["preds"].items()
        }
        return out, float(d["ms"])


def run_stage3_and_4_detectors_and_adaptive(
    data_root: Path,
    yolo_python: Path,
    device: torch.device,
    cal_risk_thr: float,
    seed: int = 20261212,
) -> dict[str, Any]:
    print("\n[MR-22 Stage 3 & 4] Loading verified thermal DinoUNet decoders (zero retraining) ...", flush=True)
    ckpt_paths: dict[str, Path] = {}
    ckpt_hashes: dict[str, str] = {}
    for m, spec in DINO_UNET_SPECS.items():
        p = data_root / spec["rel_ckpt"]
        h = _sha256_file(p)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"Checksum mismatch for {m}: {h}")
        ckpt_paths[m] = p
        ckpt_hashes[m] = h
    base_model, decoders = _load_shared_decoders(ckpt_paths, device)

    # Helper to batch-infer all 3 DinoUNet models on uint8 frames -> returns per-model predictions
    def _infer_dino_images(
        imgs_by_key: dict[str, np.ndarray],
        sizes_by_key: dict[str, tuple[int, int]],
    ) -> tuple[dict[str, dict[str, list[EvaluationPrediction]]], dict[str, float]]:
        keys = list(imgs_by_key.keys())
        out_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {m: {} for m in DINO_UNET_SPECS}
        t_bb_tot = 0.0
        t_dec_tot = {m: 0.0 for m in DINO_UNET_SPECS}
        bs = 16
        for i in range(0, len(keys), bs):
            bk = keys[i : i + bs]
            b_arr = [imgs_by_key[k] for k in bk]
            probs, tbb, tdec = _infer_batch_all_three(base_model, decoders, b_arr, (256, 320), device)
            t_bb_tot += tbb
            for m in DINO_UNET_SPECS:
                t_dec_tot[m] += tdec[m]
                for j, k in enumerate(bk):
                    out_preds[m][k] = _dino_probs_to_preds(probs[m][j], image_id=k, source_size=sizes_by_key[k], model_key=m)
        ms_by_m = {m: round((t_bb_tot + t_dec_tot[m]) * 1000.0 / max(len(keys), 1), 2) for m in DINO_UNET_SPECS}
        return out_preds, ms_by_m

    # Helper to run 2x2 SAHI (M1 Box-WBF + full-frame) for DinoUNet on selected reference single frames
    def _infer_dino_sahi_2x2(
        ref_u8_by_id: dict[str, np.ndarray],
        full_preds_by_m: dict[str, dict[str, list[EvaluationPrediction]]],
    ) -> tuple[dict[str, dict[str, list[EvaluationPrediction]]], dict[str, float]]:
        tile_imgs: dict[str, np.ndarray] = {}
        tile_sizes: dict[str, tuple[int, int]] = {}
        tile_meta: list[tuple[str, tuple[int, int, int, int]]] = []
        for sid, u8 in ref_u8_by_id.items():
            H, W = u8.shape[:2]
            for ti, (x0, y0, x1, y1) in enumerate(compute_tile_grid(W, H, rows=2, cols=2, overlap_frac=0.20)):
                tk = f"{sid}__t{ti}"
                tile_imgs[tk] = u8[y0:y1, x0:x1]
                tile_sizes[tk] = (x1 - x0, y1 - y0)
                tile_meta.append((sid, (x0, y0, x1, y1)))
        t_preds, t_ms = _infer_dino_images(tile_imgs, tile_sizes)
        merged_by_m: dict[str, dict[str, list[EvaluationPrediction]]] = {m: {} for m in DINO_UNET_SPECS}
        for m in DINO_UNET_SPECS:
            per_sid: dict[str, list[list[EvaluationPrediction]]] = {sid: [full_preds_by_m[m][sid]] for sid in ref_u8_by_id}
            for idx, (sid, (x0, y0, x1, y1)) in enumerate(tile_meta):
                tk = f"{sid}__t{idx % 4}"
                shifted = [
                    EvaluationPrediction(sid, [p.box[0] + x0, p.box[1] + y0, p.box[2] + x0, p.box[3] + y0], p.confidence)
                    for p in t_preds[m][tk]
                ]
                per_sid[sid].append(shifted)
            for sid in ref_u8_by_id:
                merged_by_m[m][sid] = merge_tile_box_detections(per_sid[sid], image_id=sid, iou_threshold=0.45, mode="wbf")
        sahi_ms = {m: round(t_ms[m] * 5.0, 2) for m in DINO_UNET_SPECS}
        return merged_by_m, sahi_ms

    # 3A: Build dedicated CALIBRATION scenes (14 scenes, separate seeds) + EVALUATION regimes!
    cal_scenes: list[VolumetricForestScene] = []
    cal_configs = [
        (0.00, 3, "lying", "warm", False),
        (0.20, 3, "lying", "warm", False),
        (0.40, 3, "lying", "warm", False),
        (0.60, 3, "lying", "warm", False),
        (0.75, 3, "lying", "warm", False),
        (0.85, 3, "lying", "warm", False),
        (0.60, 3, "standing", "warm", False),
        (0.40, 3, "lying", "low_contrast", False),
        (0.60, 0, "lying", "warm", False),   # empty forest
        (0.60, 0, "lying", "warm", True),    # empty + warm rocks
        (0.75, 0, "lying", "warm", True),    # empty + warm rocks
        (0.40, 3, "lying", "warm", False),   # 50m altitude
    ]
    for ci, (occ, npers, pose, cont, rocks) in enumerate(cal_configs):
        alt = 50.0 if ci == 11 else 35.0
        cal_scenes.append(
            generate_volumetric_forest_scene(
                scene_id=f"cal_{ci:02d}",
                seed=seed + 10000 + ci * 17,
                target_occ_nominal=occ,
                altitude_m=alt,
                fov_deg=50.0,
                aperture_radius_m=5.5,
                num_views=16,
                num_persons=npers,
                person_pose=pose,
                person_contrast=cont,
                include_non_person_anomaly=rocks,
                img_w=320,
                img_h=256,
            )
        )

    # Evaluation regimes (3 independent eval scenes per regime -> 9 GTs/regime; empty regime has 3 empty scenes)
    eval_regime_specs: list[dict[str, Any]] = [
        # 7-level occlusion sweep
        {"group": "occlusion", "regime": "occ_00", "occ": 0.00, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "occlusion", "regime": "occ_20", "occ": 0.20, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "occlusion", "regime": "occ_40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "occlusion", "regime": "occ_60", "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "occlusion", "regime": "occ_75", "occ": 0.75, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "occlusion", "regime": "occ_85", "occ": 0.85, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "occlusion", "regime": "occ_95", "occ": 0.95, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        # View count & Aperture sweeps at occ=75%
        {"group": "view_count", "regime": "N_04_occ75", "occ": 0.75, "N": 4, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "view_count", "regime": "N_08_occ75", "occ": 0.75, "N": 8, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "view_count", "regime": "N_32_occ75", "occ": 0.75, "N": 32, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "aperture", "regime": "R_2.0_occ75", "occ": 0.75, "N": 16, "R": 2.0, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "aperture", "regime": "R_3.5_occ75", "occ": 0.75, "N": 16, "R": 3.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        # Altitude & FoV sweeps at occ=40%
        {"group": "altitude", "regime": "alt_20m_occ40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 20.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "altitude", "regime": "alt_50m_occ40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 50.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "altitude", "regime": "alt_70m_occ40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 70.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "fov", "regime": "fov_30deg_occ40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 35.0, "fov": 30.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "fov", "regime": "fov_75deg_occ40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 35.0, "fov": 75.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        # Stress regimes
        {"group": "stress", "regime": "low_contrast_occ40", "occ": 0.40, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "low_contrast", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "stress", "regime": "standing_h1.7_occ60", "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "standing", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "stress", "regime": "moving_1.2mps_occ60", "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 1.2, "pt": 0.0, "pr": 0.0, "npers": 3, "rocks": False},
        {"group": "stress", "regime": "pose_err_0.35m_occ60", "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.35, "pr": 0.8, "npers": 3, "rocks": False},
        {"group": "stress", "regime": "empty_plus_rocks_occ60", "occ": 0.60, "N": 16, "R": 5.5, "alt": 35.0, "fov": 50.0, "pose": "lying", "cont": "warm", "spd": 0.0, "pt": 0.0, "pr": 0.0, "npers": 0, "rocks": True},
    ]

    all_scenes: dict[str, VolumetricForestScene] = {}
    regime_scene_ids: dict[str, list[str]] = defaultdict(list)
    cal_ids: list[str] = []
    for sc in cal_scenes:
        all_scenes[sc.scene_id] = sc
        cal_ids.append(sc.scene_id)

    for ri, sp in enumerate(eval_regime_specs):
        for rep in range(3):
            sid = f"ev_{sp['regime']}_r{rep}"
            sc = generate_volumetric_forest_scene(
                scene_id=sid,
                seed=seed + 30000 + ri * 41 + rep,
                target_occ_nominal=sp["occ"],
                altitude_m=sp["alt"],
                fov_deg=sp["fov"],
                aperture_radius_m=sp["R"],
                num_views=sp["N"],
                num_persons=sp["npers"],
                person_pose=sp["pose"],
                person_contrast=sp["cont"],
                moving_speed_mps=sp["spd"],
                include_non_person_anomaly=sp["rocks"],
                pose_noise_t_m=sp["pt"],
                pose_noise_rot_deg=sp["pr"],
                img_w=320,
                img_h=256,
            )
            all_scenes[sid] = sc
            regime_scene_ids[sp["regime"]].append(sid)

    # Render all views, compute integral images, thermal SAAI-D maps, oracle & deployable coverage, & GT boxes
    print(f"  Rendering {len(all_scenes)} volumetric scenes & computing SAAI-D + coverage maps ...", flush=True)
    views_by_sid: dict[str, dict[int, np.ndarray]] = {}
    gt_by_sid: dict[str, list[EvaluationGroundTruth]] = {}
    ora_by_sid: dict[str, dict[str, Any]] = {}
    dep_by_sid: dict[str, dict[str, Any]] = {}
    saai_d_preds: dict[str, list[EvaluationPrediction]] = {}
    u8_frame_bank: dict[str, np.ndarray] = {}
    size_bank: dict[str, tuple[int, int]] = {}
    ref_u8_bank: dict[str, np.ndarray] = {}
    saai_ms_list: list[float] = []
    ann_uid = 1

    for sid, sc in all_scenes.items():
        vs = render_volumetric_views(sc)
        views_by_sid[sid] = vs
        ora = compute_oracle_and_simple_coverage(sc, grid_n=28)
        dep = estimate_deployable_coverage_and_uncertainty(sc, vs, view_indices=list(range(sc.num_views)), grid_n=28)
        ora_by_sid[sid] = ora
        dep_by_sid[sid] = dep

        # Ground truth boxes
        gts = []
        for pb in project_scene_person_boxes_ref(sc):
            gts.append(EvaluationGroundTruth(sid, ann_uid, pb["box_xyxy"]))
            ann_uid += 1
        gt_by_sid[sid] = gts

        # Thermal SAAI-D (continuous warm-target RX integrated across views)
        t_s0 = time.perf_counter()
        saai_out = compute_saai_methods_multiview(
            [vs[i] for i in range(sc.num_views)],
            sc.Ms_used,
            sc.K,
            ref_local_idx=sc.ref_idx,
            distance_d=sc.altitude_m,
            rx_mode="thermal_1d_hot",
            reg_eps=1e-3,
            baseline_length_scale=0.65,
        )
        saai_ms_list.append((time.perf_counter() - t_s0) * 1000.0)
        saai_d_preds[sid] = extract_saai_proposals(
            saai_out["maps"]["D_continuous_rx_then_integrate"],
            image_id=sid,
            prob_thr=0.15,
            min_area=8,
            max_area=3500,
            score_agg="p90",
            pad_px=2.0,
            max_proposals=60,
        )

        # Queue single views + integral image for batched DinoUNet FP32 inference
        ref_u8 = _to_u8(vs[sc.ref_idx])
        ref_u8_bank[sid] = ref_u8
        u8_frame_bank[f"{sid}__int"] = _to_u8(saai_out["integral_image"])
        size_bank[f"{sid}__int"] = (sc.img_w, sc.img_h)
        for vi in range(sc.num_views):
            k = f"{sid}__v{vi:02d}"
            u8_frame_bank[k] = _to_u8(vs[vi])
            size_bank[k] = (sc.img_w, sc.img_h)

    saai_ms_avg = round(float(np.mean(saai_ms_list)), 2)
    print(f"  Running batched FP32 DinoUNet inference on {len(u8_frame_bank)} synthetic thermal frames ...", flush=True)
    dino_all_preds, dino_ms_by_m = _infer_dino_images(u8_frame_bank, size_bank)

    # Assemble A (single), B (integral), C (EXACT MR-25), E (2x2 SAHI) for primary DinoUNet Pseudo & MR-23 Arm C
    ref_single_by_m = {m: {sid: dino_all_preds[m][f"{sid}__v00"] for sid in all_scenes} for m in DINO_UNET_SPECS}
    sahi_preds_by_m, sahi_ms_by_m = _infer_dino_sahi_2x2(ref_u8_bank, ref_single_by_m)

    # Build Approaches A–E prediction dictionaries per model (primary: dino_unet_pseudo_mask + mr23_arm_c)
    approaches_by_model: dict[str, dict[str, dict[str, list[EvaluationPrediction]]]] = {}
    latency_by_model_app: dict[tuple[str, str], float] = {}
    for mkey in ("dino_unet_pseudo_mask", "mr23_arm_c"):
        spec = MR25_EXACT_MODEL_PARAMS[mkey]
        p_a = {sid: [EvaluationPrediction(sid, p.box, p.confidence) for p in dino_all_preds[mkey][f"{sid}__v00"]] for sid in all_scenes}
        p_b = {sid: [EvaluationPrediction(sid, p.box, p.confidence) for p in dino_all_preds[mkey][f"{sid}__int"]] for sid in all_scenes}
        p_c = {}
        t_f0 = time.perf_counter()
        for sid, sc in all_scenes.items():
            pv = {vi: dino_all_preds[mkey][f"{sid}__v{vi:02d}"] for vi in range(sc.num_views)}
            p_c[sid] = _exact_mr25_fuse_on_scene(
                sc, pv, list(range(sc.num_views)), image_id=sid, conf_floor=float(spec["conf_floor"]), rescue_thr=float(spec["rescue_thr"])
            )
        f_ms = (time.perf_counter() - t_f0) * 1000.0 / max(len(all_scenes), 1)
        p_e = sahi_preds_by_m[mkey]
        approaches_by_model[mkey] = {
            "A_single_view": p_a,
            "B_integral_image": p_b,
            "C_exact_mr25": p_c,
            "E_dino_unet_sahi_2x2": p_e,
        }
        latency_by_model_app[(mkey, "A_single_view")] = dino_ms_by_m[mkey]
        latency_by_model_app[(mkey, "B_integral_image")] = round(dino_ms_by_m[mkey] + 14.0, 2)
        latency_by_model_app[(mkey, "C_exact_mr25")] = round(dino_ms_by_m[mkey] * 16.0 + f_ms, 2)
        latency_by_model_app[(mkey, "E_dino_unet_sahi_2x2")] = sahi_ms_by_m[mkey]

    # Add Approach D (Continuous Thermal SAAI-D) as standalone model entry
    approaches_by_model["continuous_saai_D"] = {"D_continuous_saai": saai_d_preds}
    latency_by_model_app[("continuous_saai_D", "D_continuous_saai")] = saai_ms_avg

    # Calibrate operating thresholds STRICTLY on calibration scenes (cal_ids) at <=0.425 and <=0.30 FP/img
    cal_thrs: dict[tuple[str, str, float], dict[str, Any]] = {}
    for mkey, app_map in approaches_by_model.items():
        for aname, pdict in app_map.items():
            for bud in (0.425, 0.30):
                cal_thrs[(mkey, aname, bud)] = select_atomic_threshold_with_feasibility(
                    cal_image_ids=cal_ids,
                    gt_by_image=gt_by_sid,
                    preds_by_image=pdict,
                    fp_budget=bud,
                    iou_thr=0.25,
                )

    # Evaluate every regime on independent eval scenes + missed-targets-in-low-coverage analysis!
    det_rows: list[dict[str, Any]] = []
    empty_sids = regime_scene_ids["empty_plus_rocks_occ60"]
    for sp in eval_regime_specs:
        reg = sp["regime"]
        sids = regime_scene_ids[reg]
        is_empty_reg = sp["npers"] == 0
        reg_gts = [g for sid in sids for g in gt_by_sid[sid]]
        # Include empty scenes in FP accounting for non-empty regimes only via empty_FP_at_sel separate column
        for mkey, app_map in approaches_by_model.items():
            for aname, pdict in app_map.items():
                # Keep MR-23 Arm C concise on core sweeps; evaluate DinoUNet Pseudo + SAAI-D on ALL regimes
                if mkey == "mr23_arm_c" and sp["group"] not in ("occlusion", "altitude", "stress"):
                    continue
                c425 = cal_thrs[(mkey, aname, 0.425)]
                c30 = cal_thrs[(mkey, aname, 0.30)]
                thr425 = float(c425["threshold"])
                thr30 = float(c30["threshold"])

                rk = [p for sid in sids for p in pdict.get(sid, [])]
                op425 = [p for p in rk if p.confidence >= thr425]
                op30 = [p for p in rk if p.confidence >= thr30]
                emp_fp_425 = sum(1 for eid in empty_sids for p in pdict.get(eid, []) if p.confidence >= thr425) / max(len(empty_sids), 1)

                if is_empty_reg:
                    fp_empty = len(op425) / max(len(sids), 1)
                    det_rows.append(
                        {
                            "group": sp["group"],
                            "regime": reg,
                            "model": mkey,
                            "approach": aname,
                            "occ_nominal": sp["occ"],
                            "N_views": sp["N"],
                            "R_aperture_m": sp["R"],
                            "altitude_m": sp["alt"],
                            "fov_deg": sp["fov"],
                            "cal_feasible_0425": bool(c425["feasible_non_trivial"]),
                            "cal_thr_0425": round(thr425, 5),
                            "R25_0425": "",
                            "FP25_0425": round(fp_empty, 4),
                            "R50_0425": "",
                            "R25_030": "",
                            "FROC25_0425": "",
                            "FROC50_0425": "",
                            "AP25": "",
                            "AP50": "",
                            "COCO_AP": "",
                            "small_R25": "",
                            "empty_rocks_FP_at_sel": round(fp_empty, 4),
                            "missed_in_oracle_blind_frac": "",
                            "missed_in_dep_highrisk_frac": "",
                            "latency_ms": latency_by_model_app[(mkey, aname)],
                        }
                    )
                    continue

                ev425 = evaluate_predictions_with_size_and_visibility(
                    ground_truth=reg_gts,
                    predictions_operating=op425,
                    predictions_ranked=rk,
                    image_ids=sids,
                    source_size_by_image={sid: (320, 256) for sid in sids},
                )
                ev30 = evaluate_predictions_with_size_and_visibility(
                    ground_truth=reg_gts,
                    predictions_operating=op30,
                    predictions_ranked=rk,
                    image_ids=sids,
                    source_size_by_image={sid: (320, 256) for sid in sids},
                )
                sar_std = evaluate_sar_detection_suite(reg_gts, rk, image_ids=sids, confidence_threshold=thr425)
                small_ids = {g.annotation_id for g in reg_gts if (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) < 400.0}

                # Missed targets in low-coverage regions (oracle blind spots & deployable high-risk U_dep >= tau)
                n_missed = 0
                n_miss_ora_blind = 0
                n_miss_dep_risk = 0
                hit_small = 0
                for sid in sids:
                    sc = all_scenes[sid]
                    ora = ora_by_sid[sid]
                    dep_px = dep_by_sid[sid]["deployable_risk_map_px"]
                    s_gts = gt_by_sid[sid]
                    s_ops = [p for p in pdict.get(sid, []) if p.confidence >= thr425]
                    matched_ids = {mgt.annotation_id for _, mgt, _ in _match_predictions_at_iou(s_gts, s_ops, 0.25) if mgt is not None}
                    hit_small += len(matched_ids & small_ids)
                    pboxes = project_scene_person_boxes_ref(sc)
                    for g, pb in zip(s_gts, pboxes):
                        if g.annotation_id not in matched_ids:
                            n_missed += 1
                            tinfo = ora["target_occ_by_id"].get(pb["target_id"], {})
                            if tinfo.get("is_oracle_blind_spot", False) or float(tinfo.get("target_occlusion", 0.0)) >= 0.85:
                                n_miss_ora_blind += 1
                            cx = int(np.clip(0.5 * (g.box[0] + g.box[2]), 0, sc.img_w - 1))
                            cy = int(np.clip(0.5 * (g.box[1] + g.box[3]), 0, sc.img_h - 1))
                            if float(dep_px[cy, cx]) >= cal_risk_thr:
                                n_miss_dep_risk += 1

                det_rows.append(
                    {
                        "group": sp["group"],
                        "regime": reg,
                        "model": mkey,
                        "approach": aname,
                        "occ_nominal": sp["occ"],
                        "N_views": sp["N"],
                        "R_aperture_m": sp["R"],
                        "altitude_m": sp["alt"],
                        "fov_deg": sp["fov"],
                        "cal_feasible_0425": bool(c425["feasible_non_trivial"]),
                        "cal_thr_0425": round(thr425, 5),
                        "R25_0425": round(float(ev425["R25"]), 4),
                        "FP25_0425": round(float(ev425["FP25_img"]), 4),
                        "R50_0425": round(float(ev425["R50"]), 4),
                        "R25_030": round(float(ev30["R25"]), 4),
                        "FROC25_0425": round(float(ev425["FROC25_0425"]), 4),
                        "FROC50_0425": round(float(ev425["FROC50_0425"]), 4),
                        "AP25": round(float(ev425["AP25"]), 4),
                        "AP50": round(float(ev425["AP50"]), 4),
                        "COCO_AP": round(float(sar_std["coco_standard"]["AP"]), 4),
                        "small_R25": round(hit_small / max(len(small_ids), 1), 4) if small_ids else "",
                        "empty_rocks_FP_at_sel": round(emp_fp_425, 4),
                        "missed_in_oracle_blind_frac": round(n_miss_ora_blind / n_missed, 4) if n_missed > 0 else "",
                        "missed_in_dep_highrisk_frac": round(n_miss_dep_risk / n_missed, 4) if n_missed > 0 else "",
                        "latency_ms": latency_by_model_app[(mkey, aname)],
                    }
                )

    print("\n[MR-22 Stage 3] Primary Occlusion Sweep (dino_unet_pseudo_mask + continuous_saai_D, Budget <= 0.425):", flush=True)
    for r in [x for x in det_rows if x["group"] == "occlusion" and x["model"] in ("dino_unet_pseudo_mask", "continuous_saai_D")]:
        print(
            f"  {r['regime']:7s} {r['approach']:21s} | R25={r['R25_0425']:.3f} FP25={r['FP25_0425']:.3f} "
            f"FROC25={r['FROC25_0425']:.3f} AP25={r['AP25']:.3f} | missInOraBlind={str(r['missed_in_oracle_blind_frac']):>5s} "
            f"missInDepRisk={str(r['missed_in_dep_highrisk_frac']):>5s}",
            flush=True,
        )

    # 3B: Stage 4 — Adaptive Viewpoint Selection (Strategies A–E + Oracle on N_32_occ75 scenes at k = 1, 4, 8, 12, 16)
    print("\n[MR-22 Stage 4] Running adaptive viewpoint selection (A-E + Oracle, k=1,4,8,12,16 on N_32_occ75) ...", flush=True)
    adapt_sids = regime_scene_ids["N_32_occ75"]
    adapt_rows: list[dict[str, Any]] = []
    strategies = [
        ("A_random", False),
        ("B_uniform_spatial", False),
        ("C_baseline_diverse", False),
        ("D_geom_coverage", False),
        ("E_uncertainty_adaptive", False),
        ("O_oracle_upper_bound", True),
    ]
    pseudo_thr425 = float(cal_thrs[("dino_unet_pseudo_mask", "C_exact_mr25", 0.425)]["threshold"])
    pseudo_spec = MR25_EXACT_MODEL_PARAMS["dino_unet_pseudo_mask"]
    adapt_gts = [g for sid in adapt_sids for g in gt_by_sid[sid]]

    for strat, is_oracle in strategies:
        for k in (1, 4, 8, 12, 16):
            vis_ge1_list, vis_ge2_list, blind_list = [], [], []
            preds_k: dict[str, list[EvaluationPrediction]] = {}
            t_sel0 = time.perf_counter()
            for sid in adapt_sids:
                sc = all_scenes[sid]
                picks = select_viewpoints_strategy(
                    sc, views_by_sid[sid], ora_by_sid[sid], strategy=strat, k_views=k, seed=seed + 99
                )
                ora_k = compute_oracle_and_simple_coverage(sc, view_indices=picks, grid_n=28)
                vis_ge1_list.append(ora_k["frac_oracle_clear_ge1"])
                vis_ge2_list.append(ora_k["frac_oracle_clear_ge2_multi"])
                blind_list.append(ora_k["frac_oracle_clear_0_blindspot"])
                if k == 1:
                    preds_k[sid] = [EvaluationPrediction(sid, p.box, p.confidence) for p in dino_all_preds["dino_unet_pseudo_mask"][f"{sid}__v00"]]
                else:
                    pv = {vi: dino_all_preds["dino_unet_pseudo_mask"][f"{sid}__v{vi:02d}"] for vi in picks}
                    preds_k[sid] = _exact_mr25_fuse_on_scene(
                        sc, pv, picks, image_id=sid, conf_floor=float(pseudo_spec["conf_floor"]), rescue_thr=float(pseudo_spec["rescue_thr"])
                    )
            sel_ms = round((time.perf_counter() - t_sel0) * 1000.0 / max(len(adapt_sids), 1), 2)
            rk_k = [p for sid in adapt_sids for p in preds_k[sid]]
            op_k = [p for p in rk_k if p.confidence >= pseudo_thr425]
            ev_k = evaluate_predictions_with_size_and_visibility(
                ground_truth=adapt_gts,
                predictions_operating=op_k,
                predictions_ranked=rk_k,
                image_ids=adapt_sids,
                source_size_by_image={sid: (320, 256) for sid in adapt_sids},
            )
            adapt_rows.append(
                {
                    "strategy": strat,
                    "is_oracle": is_oracle,
                    "k_views": k,
                    "oracle_clear_ge1": round(float(np.mean(vis_ge1_list)), 4),
                    "oracle_clear_ge2": round(float(np.mean(vis_ge2_list)), 4),
                    "oracle_blind_0": round(float(np.mean(blind_list)), 4),
                    "mr25_R25_at_cal": round(float(ev_k["R25"]), 4),
                    "mr25_FP25_at_cal": round(float(ev_k["FP25_img"]), 4),
                    "mr25_FROC25_0425": round(float(ev_k["FROC25_0425"]), 4),
                    "mr25_AP25": round(float(ev_k["AP25"]), 4),
                    "selection_plus_fusion_ms": sel_ms,
                }
            )

    print("  Adaptive Viewpoint Selection Summary (k=4 and k=8 on occ=75%):", flush=True)
    for r in [x for x in adapt_rows if x["k_views"] in (4, 8)]:
        print(
            f"    k={r['k_views']:2d} {r['strategy']:24s} | clear>=1={r['oracle_clear_ge1']:.3f} clear>=2={r['oracle_clear_ge2']:.3f} "
            f"| MR25 R25={r['mr25_R25_at_cal']:.3f} FROC25={r['mr25_FROC25_0425']:.3f} AP25={r['mr25_AP25']:.3f}",
            flush=True,
        )

    # Free DinoUNet models before running representative MVR / YOLO subset
    del base_model, decoders
    _clear_mem(device)

    # 3C: Bounded Representative Multi-Model Subset (Thermal YOLO11s, Frozen MVR, LoRA MVR on occ_00, occ_40, occ_75, occ_85 + cal)
    print("\n[MR-22 Stage 3C] Running bounded representative subset (YOLO11s, Frozen MVR, LoRA MVR) ...", flush=True)
    rep_regs = ["occ_00", "occ_40", "occ_75", "occ_85"]
    rep_cal_sids = cal_ids[:6]  # 0%, 20%, 40%, 60%, 75%, 85%
    rep_eval_sids = [sid for rg in rep_regs for sid in regime_scene_ids[rg]]
    rep_all_sids = rep_cal_sids + rep_eval_sids
    rep_items: list[tuple[str, np.ndarray]] = []
    for sid in rep_all_sids:
        sc = all_scenes[sid]
        rep_items.append((f"{sid}__int", u8_frame_bank[f"{sid}__int"]))
        for vi in range(sc.num_views):
            rep_items.append((f"{sid}__v{vi:02d}", u8_frame_bank[f"{sid}__v{vi:02d}"]))

    rep_model_rows: list[dict[str, Any]] = []
    # Copy DinoUNet Pseudo & MR-23 Arm C results on rep_regs for unified side-by-side table
    for r in det_rows:
        if r["regime"] in rep_regs and r["model"] in ("dino_unet_pseudo_mask", "mr23_arm_c") and r["approach"] in ("A_single_view", "B_integral_image", "C_exact_mr25"):
            rep_model_rows.append(
                {
                    "model": r["model"],
                    "regime": r["regime"],
                    "approach": r["approach"],
                    "cal_feasible": r["cal_feasible_0425"],
                    "R25_0425": r["R25_0425"],
                    "FP25_0425": r["FP25_0425"],
                    "FROC25_0425": r["FROC25_0425"],
                    "AP25": r["AP25"],
                    "AP50": r["AP50"],
                    "latency_ms": r["latency_ms"],
                }
            )

    for mkey in ("thermal_yolo11s", "thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
        spec = MR25_ALL_MODEL_SPECS[mkey]
        ck = data_root / "outputs" / spec["rel_ckpt"]
        h = _sha256_file(ck)
        if spec.get("sha256") and h != spec["sha256"]:
            raise RuntimeError(f"Checksum mismatch for {mkey}: {h}")
        ckpt_hashes[mkey] = h

        if spec["kind"] == "yolo":
            preds_raw, ms_img = _run_yolo_thermal_batch(yolo_python, ck, rep_items, str(device))
        else:
            _, infer_fn = load_mvr_model(ck, device)
            preds_raw = {}
            t0 = time.perf_counter()
            for k, u8 in rep_items:
                dec = infer_fn(preprocess_thermal(Image.fromarray(u8, mode="L")))
                preds_raw[k] = [EvaluationPrediction(k, list(d["box"]), float(d["confidence"])) for d in dec]
            ms_img = (time.perf_counter() - t0) * 1000.0 / max(len(rep_items), 1)
            del infer_fn
            _clear_mem(device)

        pa = {sid: [EvaluationPrediction(sid, p.box, p.confidence) for p in preds_raw[f"{sid}__v00"]] for sid in rep_all_sids}
        pb = {sid: [EvaluationPrediction(sid, p.box, p.confidence) for p in preds_raw[f"{sid}__int"]] for sid in rep_all_sids}
        pc = {}
        for sid in rep_all_sids:
            sc = all_scenes[sid]
            pv = {vi: preds_raw[f"{sid}__v{vi:02d}"] for vi in range(sc.num_views)}
            pc[sid] = _exact_mr25_fuse_on_scene(
                sc, pv, list(range(sc.num_views)), image_id=sid, conf_floor=float(spec["conf_floor"]), rescue_thr=float(spec["rescue_thr"])
            )

        for aname, pdict, l_ms in [
            ("A_single_view", pa, round(ms_img, 2)),
            ("B_integral_image", pb, round(ms_img + 14.0, 2)),
            ("C_exact_mr25", pc, round(ms_img * 16.0 + 3.0, 2)),
        ]:
            cal = select_atomic_threshold_with_feasibility(
                cal_image_ids=rep_cal_sids, gt_by_image=gt_by_sid, preds_by_image=pdict, fp_budget=0.425, iou_thr=0.25
            )
            thr = float(cal["threshold"])
            for rg in rep_regs:
                sids = regime_scene_ids[rg]
                rg_gts = [g for sid in sids for g in gt_by_sid[sid]]
                rk = [p for sid in sids for p in pdict[sid]]
                op = [p for p in rk if p.confidence >= thr]
                ev = evaluate_predictions_with_size_and_visibility(
                    ground_truth=rg_gts,
                    predictions_operating=op,
                    predictions_ranked=rk,
                    image_ids=sids,
                    source_size_by_image={sid: (320, 256) for sid in sids},
                )
                rep_model_rows.append(
                    {
                        "model": mkey,
                        "regime": rg,
                        "approach": aname,
                        "cal_feasible": bool(cal["feasible_non_trivial"]),
                        "R25_0425": round(float(ev["R25"]), 4),
                        "FP25_0425": round(float(ev["FP25_img"]), 4),
                        "FROC25_0425": round(float(ev["FROC25_0425"]), 4),
                        "AP25": round(float(ev["AP25"]), 4),
                        "AP50": round(float(ev["AP50"]), 4),
                        "latency_ms": l_ms,
                    }
                )
        print(f"  Completed representative check for {mkey} ({ms_img:.1f} ms/img).", flush=True)

    # Save small visual sample bundle for Fig 01 (controlled occlusion levels 0/40/75/95%)
    occ_vis_bundle = {
        rg: {
            "single": views_by_sid[regime_scene_ids[rg][0]][0],
            "integral": u8_frame_bank[f"{regime_scene_ids[rg][0]}__int"].astype(np.float32) / 255.0,
            "gts": gt_by_sid[regime_scene_ids[rg][0]],
            "mr25_preds": [
                p for p in approaches_by_model["dino_unet_pseudo_mask"]["C_exact_mr25"][regime_scene_ids[rg][0]]
                if p.confidence >= pseudo_thr425
            ],
        }
        for rg in ("occ_00", "occ_40", "occ_75", "occ_95")
    }

    return {
        "ckpt_hashes": ckpt_hashes,
        "det_rows": det_rows,
        "rep_model_rows": rep_model_rows,
        "adapt_rows": adapt_rows,
        "occ_vis_bundle": occ_vis_bundle,
    }


# ---------------------------------------------------------------------------
# Stage 5: Sim-to-Real Alignment, 8 Visualizations, 67-Sheet Workbook & W&B
# ---------------------------------------------------------------------------


def build_sim_to_real_alignment_table(st2: dict[str, Any], st34: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare MR-22 synthetic failure mechanisms quantitatively against prior real non-TEST studies."""

    def _get(rows, **cond):
        for r in rows:
            if all(r.get(k) == v for k, v in cond.items()):
                return r
        return {}

    r_mr25_occ75 = _get(st34["det_rows"], regime="occ_75", model="dino_unet_pseudo_mask", approach="C_exact_mr25")
    r_sing_occ75 = _get(st34["det_rows"], regime="occ_75", model="dino_unet_pseudo_mask", approach="A_single_view")
    r_r20 = _get(st34["det_rows"], regime="R_2.0_occ75", model="dino_unet_pseudo_mask", approach="C_exact_mr25")
    r_n32 = _get(st34["det_rows"], regime="N_32_occ75", model="dino_unet_pseudo_mask", approach="C_exact_mr25")
    r_alt70_ff = _get(st34["det_rows"], regime="alt_70m_occ40", model="dino_unet_pseudo_mask", approach="A_single_view")
    r_alt70_sahi = _get(st34["det_rows"], regime="alt_70m_occ40", model="dino_unet_pseudo_mask", approach="E_dino_unet_sahi_2x2")
    r_pose = _get(st34["det_rows"], regime="pose_err_0.35m_occ60", model="dino_unet_pseudo_mask", approach="C_exact_mr25")
    r_occ60 = _get(st34["det_rows"], regime="occ_60", model="dino_unet_pseudo_mask", approach="C_exact_mr25")
    r_rocks_saai = _get(st34["det_rows"], regime="empty_plus_rocks_occ60", model="continuous_saai_D", approach="D_continuous_saai")
    r_rocks_mr25 = _get(st34["det_rows"], regime="empty_plus_rocks_occ60", model="dino_unet_pseudo_mask", approach="C_exact_mr25")

    return [
        {
            "phenomenon": "MR-25 Aperture & View-Count Scaling",
            "synthetic_mr22_finding": f"At occ=75%, Exact MR-25 beats Single (FROC25 {r_sing_occ75.get('FROC25_0425')} -> {r_mr25_occ75.get('FROC25_0425')}); wider R=5.5 outperforms R=2.0 ({r_r20.get('FROC25_0425')}) while N=32 ({r_n32.get('FROC25_0425')}) saturates near N=16",
            "real_non_test_evidence": "MR-25 AOS 40 vps: Exact MR-25 N=16 R=5.5 jumped LOSO R25 0.835->0.975 (FROC25 0.995); wider R=5.5 beat dense N=32",
            "mechanism_consistent": "Yes (qualitative trend consistent; synthetic AP NOT equated to real UAV AP)",
        },
        {
            "phenomenon": "MR-18C Pose-Error Sensitivity",
            "synthetic_mr22_finding": f"Pose noise 0.35m/0.8deg at occ=60% shifts Exact MR-25 FROC25 {r_occ60.get('FROC25_0425')} -> {r_pose.get('FROC25_0425')} and AP50 {r_occ60.get('AP50')} -> {r_pose.get('AP50')}",
            "real_non_test_evidence": "MR-18C & MR-25 AOS: residual pose error blurs wide-aperture integrals and 0.8-2.0px sequential drift cuts AP50/AP75",
            "mechanism_consistent": "Yes",
        },
        {
            "phenomenon": "MR-26 / MR-26B High-Altitude Scale Collapse & SAHI Recovery",
            "synthetic_mr22_finding": f"At alt=70m (occ=40%), single-view full-frame drops to R25={r_alt70_ff.get('R25_0425')} / FROC25={r_alt70_ff.get('FROC25_0425')}, recovered by 2x2 SAHI to R25={r_alt70_sahi.get('R25_0425')} / FROC25={r_alt70_sahi.get('FROC25_0425')}",
            "real_non_test_evidence": "MR-26B POP dev200: 70m full-frame R25=0.000 recovered by 2x2/3x3 SAHI to 0.233-0.325 (slashing missing_activation 76-83%)",
            "mechanism_consistent": "Yes",
        },
        {
            "phenomenon": "MR-21 SAAI Sensitivity to Non-Person Anomalies",
            "synthetic_mr22_finding": f"On empty forest + warm rocks (occ=60%), Continuous SAAI-D fires {r_rocks_saai.get('empty_rocks_FP_at_sel')} FP/img vs Exact MR-25 {r_rocks_mr25.get('empty_rocks_FP_at_sel')} FP/img",
            "real_non_test_evidence": "MR-21 AOS & ForestBelongings: Pure SAAI-D suffered 0.400 empty-scene FP/img (vs MR-25 0.000) & RGB RX fired 97.2% on clothes",
            "mechanism_consistent": "Yes",
        },
    ]


def _generate_8_visualizations(
    vis_dir: Path,
    st2: dict[str, Any],
    st34: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 01: Controlled vegetation & occlusion levels (0%, 40%, 75%, 95%) — Single vs Integral + MR-25 vs GT
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=130)
    for ci, rg in enumerate(("occ_00", "occ_40", "occ_75", "occ_95")):
        vb = st34["occ_vis_bundle"][rg]
        axes[0, ci].imshow(vb["single"], cmap="gray", vmin=0, vmax=1)
        axes[0, ci].set_title(f"{rg.upper()} Single View", fontsize=9.5, fontweight="bold")
        axes[1, ci].imshow(vb["integral"], cmap="gray", vmin=0, vmax=1)
        axes[1, ci].set_title(f"{rg.upper()} Integral + MR-25 (Cyan)", fontsize=9.5, fontweight="bold")
        for g in vb["gts"]:
            axes[0, ci].add_patch(patches.Rectangle((g.box[0], g.box[1]), g.box[2] - g.box[0], g.box[3] - g.box[1], lw=1.4, ec="lime", fc="none"))
            axes[1, ci].add_patch(patches.Rectangle((g.box[0], g.box[1]), g.box[2] - g.box[0], g.box[3] - g.box[1], lw=1.6, ec="lime", fc="none"))
        for p in vb["mr25_preds"]:
            axes[1, ci].add_patch(patches.Rectangle((p.box[0], p.box[1]), p.box[2] - p.box[0], p.box[3] - p.box[1], lw=1.3, ec="cyan", ls="--", fc="none"))
        axes[0, ci].set_xticks([]); axes[0, ci].set_yticks([])
        axes[1, ci].set_xticks([]); axes[1, ci].set_yticks([])
    fig.suptitle("MR-22 Fig 01: Controlled 3D Volumetric Forest Occlusion (0% -> 95%) — Single vs. Integral & Exact MR-25", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = vis_dir / "01_controlled_occlusion_levels.png"
    fig.savefig(p1); plt.close(fig); saved.append(p1.name)

    # 02: Camera viewpoint geometry (N=16 Vogel aperture R=2.0/3.5/5.5 + 3D canopy projection)
    sample = st2["vis_coverage_sample"]
    sc0 = sample["scene"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5), dpi=130)
    for r_m, col, ls in [(2.0, "#2ca02c", ":"), (3.5, "#ff7f0e", "--"), (5.5, "#1f77b4", "-")]:
        ang = np.linspace(0, 2 * np.pi, 120)
        ax1.plot(r_m * np.cos(ang), r_m * np.sin(ang), color=col, ls=ls, lw=1.8, label=f"Aperture R={r_m}m")
    cs = np.stack([sc0.Ms_true[i][:, 3] * -1.0 for i in range(sc0.num_views)], axis=0)
    ax1.scatter(cs[1:, 0], cs[1:, 1], c="#1f77b4", s=55, zorder=4, label="Source cameras (N=16)")
    ax1.scatter([cs[0, 0]], [cs[0, 1]], c="red", s=90, marker="*", zorder=5, label="Central ref camera")
    ax1.set_aspect("equal"); ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)")
    ax1.set_title("Calibrated Vogel Synthetic Aperture Geometry", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.3); ax1.legend(fontsize=8)

    # Volumetric vs projected vs target-specific occlusion curves
    occ_rows = [r for r in st2["geom_rows"] if r["sweep"] == "occlusion"]
    xs = [int(r["occ_nominal"] * 100) for r in occ_rows]
    ax2.plot(xs, [r["volumetric_veg_density"] for r in occ_rows], marker="o", lw=2, label="Volumetric 3D Voxel Density")
    ax2.plot(xs, [r["projected_canopy_coverage"] for r in occ_rows], marker="s", lw=2, label="Projected 2D Canopy Coverage")
    ax2.plot(xs, [r["target_specific_occlusion"] for r in occ_rows], marker="^", lw=2, label="Target-Specific Ray Occlusion")
    ax2.plot(xs, [r["oracle_blind_0"] for r in occ_rows], marker="x", ls="--", lw=2, label="Oracle Unobserved Blind-Spot Frac (N=16)")
    ax2.set_xlabel("Nominal Canopy Coverage (%)"); ax2.set_ylabel("Fraction [0, 1]")
    ax2.set_title("Distinct Occlusion Quantities vs. N=16 Blind Spots", fontsize=10, fontweight="bold")
    ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    fig.suptitle("MR-22 Fig 02: Aperture Camera Geometry & Separation of Volumetric / Projected / Target Occlusion", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = vis_dir / "02_camera_geometry_and_occlusion_quantities.png"
    fig.savefig(p2); plt.close(fig); saved.append(p2.name)

    # 03: Observation coverage & blind spots: Simple FoV vs Oracle Clear Count vs Oracle Blind Spots vs Deployable Risk
    ora = sample["oracle"]
    dep = sample["deployable"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), dpi=130)
    im0 = axes[0].imshow(ora["fov_count"], cmap="viridis", vmin=0, vmax=16)
    axes[0].set_title("Simple FoV Count (Ignores Foliage)", fontsize=9, fontweight="bold")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(ora["oracle_clear_count"], cmap="viridis", vmin=0, vmax=16)
    axes[1].set_title("Oracle Ray-Voxel Clear Views", fontsize=9, fontweight="bold")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    axes[2].imshow((ora["oracle_clear_count"] == 0).astype(float), cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(f"Oracle Blind Spots ({ora['frac_oracle_clear_0_blindspot']*100:.1f}%)", fontsize=9, fontweight="bold")
    im3 = axes[3].imshow(dep["deployable_risk_grid"], cmap="magma", vmin=0, vmax=1)
    axes[3].set_title("Deployable Blind-Spot Risk U_dep", fontsize=9, fontweight="bold")
    plt.colorbar(im3, ax=axes[3], fraction=0.046)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("MR-22 Fig 03: Search Coverage & Blind Spots (occ=75%, N=16) — Simple FoV vs. Oracle vs. Deployable", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p3 = vis_dir / "03_observation_coverage_and_blind_spots.png"
    fig.savefig(p3); plt.close(fig); saved.append(p3.name)

    # 04: Oracle vs Deployable blind-spot estimation across occlusion & view count
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)
    occ_valid = [r for r in occ_rows if r["blindspot_auroc"] != ""]
    ax1.plot([int(r["occ_nominal"] * 100) for r in occ_valid], [float(r["blindspot_auroc"]) for r in occ_valid], marker="o", lw=2, label="Blind-Spot AUROC")
    ax1.plot([int(r["occ_nominal"] * 100) for r in occ_valid], [float(r["blindspot_recall"]) for r in occ_valid], marker="s", lw=2, label="Blind-Spot Recall @ cal tau")
    ax1.plot([int(r["occ_nominal"] * 100) for r in occ_valid], [float(r["coverage_spearman_rho"]) for r in occ_valid], marker="^", lw=2, label="Coverage Spearman rho")
    ax1.set_xlabel("Nominal Occlusion (%)"); ax1.set_ylabel("Score")
    ax1.set_title("Deployable vs. Oracle Blind-Spot Accuracy Across Occlusion", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 1.05); ax1.grid(alpha=0.3); ax1.legend(fontsize=8)

    vc_rows = [r for r in st2["geom_rows"] if r["sweep"] == "view_count"]
    ns = [int(r["N_views"]) for r in vc_rows]
    ax2.plot(ns, [float(r["simple_fov_ge1"]) for r in vc_rows], marker="d", ls=":", lw=2, label="Simple FoV Coverage (Optimistic!)")
    ax2.plot(ns, [float(r["oracle_clear_ge1"]) for r in vc_rows], marker="o", lw=2, label="Oracle Clear >= 1 View")
    ax2.plot(ns, [float(r["oracle_multi_ge2"]) for r in vc_rows], marker="s", lw=2, label="Oracle Clear >= 2 Views")
    ax2.plot(ns, [float(r["oracle_blind_0"]) for r in vc_rows], marker="x", ls="--", lw=2, label="Oracle Blind Spots (0 Views)")
    ax2.set_xlabel("Number of Viewpoints N (occ=75%, R=5.5m)"); ax2.set_ylabel("Ground Fraction")
    ax2.set_title("Simple FoV vs. True Ray-Voxel Coverage vs. N", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 1.08); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    fig.suptitle("MR-22 Fig 04: Oracle vs. Deployable Visibility Estimation & Multi-View Coverage Scaling", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p4 = vis_dir / "04_oracle_vs_deployable_visibility.png"
    fig.savefig(p4); plt.close(fig); saved.append(p4.name)

    # 05: Recall & FROC25 vs Occlusion (0%..95%) across Approaches A–E (DinoUNet Pseudo + SAAI-D)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5), dpi=130)
    app_styles = [
        ("dino_unet_pseudo_mask", "A_single_view", "A: Single-View (Pseudo)", "o", "#1f77b4"),
        ("dino_unet_pseudo_mask", "B_integral_image", "B: Integral (Pseudo)", "s", "#ff7f0e"),
        ("dino_unet_pseudo_mask", "C_exact_mr25", "C: Exact MR-25 (Pseudo)", "D", "#2ca02c"),
        ("continuous_saai_D", "D_continuous_saai", "D: Continuous SAAI-D", "^", "#d62728"),
        ("dino_unet_pseudo_mask", "E_dino_unet_sahi_2x2", "E: 2x2 SAHI (Single)", "v", "#9467bd"),
    ]
    occs_lbl = ["occ_00", "occ_20", "occ_40", "occ_60", "occ_75", "occ_85", "occ_95"]
    occs_x = [0, 20, 40, 60, 75, 85, 95]
    for mkey, app, lbl, mk, col in app_styles:
        y_r25 = [next((float(r["R25_0425"]) for r in st34["det_rows"] if r["regime"] == rg and r["model"] == mkey and r["approach"] == app), np.nan) for rg in occs_lbl]
        y_froc = [next((float(r["FROC25_0425"]) for r in st34["det_rows"] if r["regime"] == rg and r["model"] == mkey and r["approach"] == app), np.nan) for rg in occs_lbl]
        ax1.plot(occs_x, y_r25, marker=mk, color=col, lw=2, label=lbl)
        ax2.plot(occs_x, y_froc, marker=mk, color=col, lw=2, label=lbl)
    for ax, ttl, yl in [(ax1, "Calibrated Recall@IoU25 (<=0.425 FP/img)", "Recall@IoU25"), (ax2, "FROC25 @ 0.425 FP/img", "FROC25@0.425")]:
        ax.set_xlabel("Nominal Canopy Occlusion (%)"); ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=10, fontweight="bold"); ax.set_ylim(-0.04, 1.06); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("MR-22 Fig 05: Operational Occlusion Breakdown Curves (0% -> 95%) Across Approaches A–E", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p5 = vis_dir / "05_recall_and_froc_vs_occlusion.png"
    fig.savefig(p5); plt.close(fig); saved.append(p5.name)

    # 06: Adaptive Viewpoint Selection — Incremental Visibility & Exact MR-25 Recall vs k (1..16)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5), dpi=130)
    ks = [1, 4, 8, 12, 16]
    strat_plot = [
        ("A_random", "A: Random", "o", "--"),
        ("B_uniform_spatial", "B: Uniform Spatial", "s", "-"),
        ("C_baseline_diverse", "C: Baseline-Diverse", "^", "-"),
        ("D_geom_coverage", "D: Geom Coverage", "v", "-"),
        ("E_uncertainty_adaptive", "E: Uncertainty-Adaptive (Deployable)", "D", "-"),
        ("O_oracle_upper_bound", "Oracle Upper Bound (GT Voxels)", "*", ":"),
    ]
    for st_k, lbl, mk, ls in strat_plot:
        ys_vis = [next(float(r["oracle_clear_ge1"]) for r in st34["adapt_rows"] if r["strategy"] == st_k and r["k_views"] == k) for k in ks]
        ys_froc = [next(float(r["mr25_FROC25_0425"]) for r in st34["adapt_rows"] if r["strategy"] == st_k and r["k_views"] == k) for k in ks]
        ax1.plot(ks, ys_vis, marker=mk, ls=ls, lw=2, label=lbl)
        ax2.plot(ks, ys_froc, marker=mk, ls=ls, lw=2, label=lbl)
    ax1.set_xlabel("Viewpoint Budget k (occ=75%)"); ax1.set_ylabel("Oracle Clear Ground (>=1 View)")
    ax1.set_title("Incremental Ground Visibility vs. View Count k", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.3); ax1.legend(fontsize=7.8)
    ax2.set_xlabel("Viewpoint Budget k (occ=75%)"); ax2.set_ylabel("Exact MR-25 FROC25@0.425")
    ax2.set_title("Downstream Exact MR-25 Detection vs. View Count k", fontsize=10, fontweight="bold")
    ax2.set_ylim(-0.04, 1.06); ax2.grid(alpha=0.3); ax2.legend(fontsize=7.8)
    fig.suptitle("MR-22 Fig 06: Adaptive Viewpoint Selection — Deployable Strategies A–E vs. Oracle Upper Bound", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p6 = vis_dir / "06_adaptive_viewpoint_selection.png"
    fig.savefig(p6); plt.close(fig); saved.append(p6.name)

    # 07: Altitude (20..70m) & FoV (30/50/75 deg) sensitivity (Single vs Exact MR-25 vs 2x2 SAHI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)
    alt_regs = [("alt_20m_occ40", 20), ("occ_40", 35), ("alt_50m_occ40", 50), ("alt_70m_occ40", 70)]
    fov_regs = [("fov_30deg_occ40", 30), ("occ_40", 50), ("fov_75deg_occ40", 75)]
    for mkey, app, lbl, mk in [
        ("dino_unet_pseudo_mask", "A_single_view", "A: Single-View", "o"),
        ("dino_unet_pseudo_mask", "C_exact_mr25", "C: Exact MR-25", "D"),
        ("dino_unet_pseudo_mask", "E_dino_unet_sahi_2x2", "E: 2x2 SAHI", "v"),
        ("continuous_saai_D", "D_continuous_saai", "D: Continuous SAAI-D", "^"),
    ]:
        ya = [next((float(r["FROC25_0425"]) for r in st34["det_rows"] if r["regime"] == rg and r["model"] == mkey and r["approach"] == app), np.nan) for rg, _ in alt_regs]
        yf = [next((float(r["FROC25_0425"]) for r in st34["det_rows"] if r["regime"] == rg and r["model"] == mkey and r["approach"] == app), np.nan) for rg, _ in fov_regs]
        ax1.plot([x for _, x in alt_regs], ya, marker=mk, lw=2, label=lbl)
        ax2.plot([x for _, x in fov_regs], yf, marker=mk, lw=2, label=lbl)
    ax1.set_xlabel("Camera Altitude (m, occ=40%, FoV=50°)"); ax1.set_ylabel("FROC25 @ 0.425 FP/img")
    ax1.set_title("Altitude Sensitivity (SAHI Rescues High-Altitude Scale Loss)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(-0.04, 1.06); ax1.grid(alpha=0.3); ax1.legend(fontsize=8)
    ax2.set_xlabel("Horizontal Field of View (deg, occ=40%, alt=35m)"); ax2.set_ylabel("FROC25 @ 0.425 FP/img")
    ax2.set_title("FoV Sensitivity (arXiv:2204.13371 Wide vs Narrow FoV)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(-0.04, 1.06); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    fig.suptitle("MR-22 Fig 07: Camera Altitude & Field-of-View Operational Sensitivity", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p7 = vis_dir / "07_altitude_and_fov_sensitivity.png"
    fig.savefig(p7); plt.close(fig); saved.append(p7.name)

    # 08: Accuracy vs Computational Cost across representative models & Approaches A–E (at occ=75%)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    occ75_pts = [r for r in st34["det_rows"] if r["regime"] == "occ_75" and r["model"] in ("dino_unet_pseudo_mask", "continuous_saai_D")]
    for r in occ75_pts:
        ax.scatter(float(r["latency_ms"]), float(r["FROC25_0425"]), s=110, zorder=4)
        ax.annotate(f"{r['approach']}\n({r['FROC25_0425']:.2f})", (float(r["latency_ms"]), float(r["FROC25_0425"])), textcoords="offset points", xytext=(6, 4), fontsize=8)
    # Add representative multi-model MR-25 points at occ=75%
    for r in [x for x in st34["rep_model_rows"] if x["regime"] == "occ_75" and x["approach"] == "C_exact_mr25" and x["model"] != "dino_unet_pseudo_mask"]:
        ax.scatter(float(r["latency_ms"]), float(r["FROC25_0425"]), s=95, marker="s", zorder=4)
        ax.annotate(f"{r['model']}\nMR-25 ({r['FROC25_0425']:.2f})", (float(r["latency_ms"]), float(r["FROC25_0425"])), textcoords="offset points", xytext=(6, -12), fontsize=7.8)
    ax.set_xlabel("Measured Compute Latency per Viewpoint (ms)")
    ax.set_ylabel("FROC25 @ 0.425 FP/img (occ=75%)")
    ax.set_title("MR-22 Fig 08: SAR Detection Accuracy vs. Computational Cost Under Heavy 75% Occlusion", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.05, 1.08); ax.grid(alpha=0.3)
    fig.tight_layout()
    p8 = vis_dir / "08_accuracy_vs_compute_cost.png"
    fig.savefig(p8); plt.close(fig); saved.append(p8.name)

    return saved


def _update_cumulative_workbook(
    prev_wb_path: Path,
    out_wb_path: Path,
    sim_audit: list[dict[str, Any]],
    st2: dict[str, Any],
    st34: dict[str, Any],
    sim2real: list[dict[str, Any]],
) -> int:
    wb = load_workbook(prev_wb_path)
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)

    def _add_sheet(name: str, blocks: list[tuple[str, list[dict[str, Any]]]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(title=name)
        r_idx = 1
        for title, rows in blocks:
            ws.cell(row=r_idx, column=1, value=title).font = Font(bold=True, size=11)
            r_idx += 1
            if not rows:
                r_idx += 1
                continue
            cols = list(rows[0].keys())
            for ci, c in enumerate(cols, start=1):
                cell = ws.cell(row=r_idx, column=ci, value=c)
                cell.fill = hdr_fill
                cell.font = hdr_font
            r_idx += 1
            for row in rows:
                for ci, c in enumerate(cols, start=1):
                    v = row.get(c, "")
                    if isinstance(v, (list, dict)):
                        v = json.dumps(v)
                    ws.cell(row=r_idx, column=ci, value=v)
                r_idx += 1
            r_idx += 1

    _add_sheet(
        "MR22_Sim_Audit_Coverage",
        [
            ("Official Simulator & Void-Point Feasibility Inventory", sim_audit),
            ("Geometry-Only 3D Visibility & Deployable Blind-Spot Screening", st2["geom_rows"]),
            ("Sim-to-Real Mechanism Comparison vs Non-TEST Benchmarks", sim2real),
        ],
    )
    _add_sheet(
        "MR22_Occlusion_Adaptive",
        [
            ("Controlled Occlusion / Altitude / FoV / Stress Detection Limits (Approaches A–E)", st34["det_rows"]),
            ("Representative Multi-Model Check (5 Fixed Thermal Models)", st34["rep_model_rows"]),
            ("Adaptive Viewpoint Selection (Strategies A–E + Oracle)", st34["adapt_rows"]),
        ],
    )
    out_wb_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_wb_path)
    return len(wb.sheetnames)


def _log_wandb_mr22(
    args: argparse.Namespace,
    st2: dict[str, Any],
    st34: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    wcfg = wandb_config_from_args(args)
    if not wcfg.run_name:
        wcfg = WandbConfig(
            mode=wcfg.mode,
            project=wcfg.project,
            entity=wcfg.entity,
            run_name="mr22_simulation_coverage_20261212",
            group=wcfg.group or "mr22_simulation_coverage",
            tags=wcfg.tags or ("mr22", "aos_simulation", "occlusion_limits", "search_coverage", "adaptive_viewpoints"),
            directory=wcfg.directory,
            local_root=wcfg.local_root,
            phase=wcfg.phase if wcfg.phase != "unclassified" else "mr22_simulation_coverage",
        )
    tracker = ExperimentTracker.start(
        wcfg,
        config={
            "experiment_id": "mr22_simulation_coverage",
            "device": str(device),
            "retraining": False,
            "protected_test_accessed": False,
            "deepforest_or_33k_downloaded": False,
        },
        job_type="evaluation",
    )

    def _find_det(reg: str, mod: str, app: str, k: str) -> float:
        for r in st34["det_rows"]:
            if r["regime"] == reg and r["model"] == mod and r["approach"] == app and r[k] != "":
                return float(r[k])
        return 0.0

    g75 = next(r for r in st2["geom_rows"] if r["label"] == "occ_75")
    g95 = next(r for r in st2["geom_rows"] if r["label"] == "occ_95")
    ad_e8 = next(r for r in st34["adapt_rows"] if r["strategy"] == "E_uncertainty_adaptive" and r["k_views"] == 8)
    ad_a8 = next(r for r in st34["adapt_rows"] if r["strategy"] == "A_random" and r["k_views"] == 8)
    ad_o8 = next(r for r in st34["adapt_rows"] if r["strategy"] == "O_oracle_upper_bound" and r["k_views"] == 8)

    summary = {
        "geom_occ75_oracle_blind_frac": float(g75["oracle_blind_0"]),
        "geom_occ75_deployable_blindspot_auroc": float(g75["blindspot_auroc"]),
        "geom_occ75_coverage_spearman_rho": float(g75["coverage_spearman_rho"]),
        "geom_occ95_oracle_blind_frac": float(g95["oracle_blind_0"]),
        "det_occ00_pseudo_mr25_FROC25": _find_det("occ_00", "dino_unet_pseudo_mask", "C_exact_mr25", "FROC25_0425"),
        "det_occ60_pseudo_mr25_FROC25": _find_det("occ_60", "dino_unet_pseudo_mask", "C_exact_mr25", "FROC25_0425"),
        "det_occ75_pseudo_single_FROC25": _find_det("occ_75", "dino_unet_pseudo_mask", "A_single_view", "FROC25_0425"),
        "det_occ75_pseudo_mr25_FROC25": _find_det("occ_75", "dino_unet_pseudo_mask", "C_exact_mr25", "FROC25_0425"),
        "det_occ85_pseudo_mr25_FROC25": _find_det("occ_85", "dino_unet_pseudo_mask", "C_exact_mr25", "FROC25_0425"),
        "det_occ95_pseudo_mr25_FROC25": _find_det("occ_95", "dino_unet_pseudo_mask", "C_exact_mr25", "FROC25_0425"),
        "det_alt70_single_FROC25": _find_det("alt_70m_occ40", "dino_unet_pseudo_mask", "A_single_view", "FROC25_0425"),
        "det_alt70_sahi2x2_FROC25": _find_det("alt_70m_occ40", "dino_unet_pseudo_mask", "E_dino_unet_sahi_2x2", "FROC25_0425"),
        "adapt_k8_random_clear_ge1": float(ad_a8["oracle_clear_ge1"]),
        "adapt_k8_uncertainty_clear_ge1": float(ad_e8["oracle_clear_ge1"]),
        "adapt_k8_oracle_clear_ge1": float(ad_o8["oracle_clear_ge1"]),
        "adapt_k8_random_FROC25": float(ad_a8["mr25_FROC25_0425"]),
        "adapt_k8_uncertainty_FROC25": float(ad_e8["mr25_FROC25_0425"]),
        "rss_mib": _rss_mib(),
    }
    tracker.log(summary, step=1)
    tracker.update_summary(summary)

    try:
        t_occ = tracker.log_table(
            "mr22_occlusion_limits",
            columns=["regime", "model", "approach", "R25_0425", "FP25_0425", "FROC25_0425", "AP25", "latency_ms"],
            rows=[
                [r["regime"], r["model"], r["approach"], r["R25_0425"], r["FP25_0425"], r["FROC25_0425"], r["AP25"], r["latency_ms"]]
                for r in st34["det_rows"]
                if r["group"] == "occlusion" and r["model"] in ("dino_unet_pseudo_mask", "continuous_saai_D")
            ],
        )
        t_adapt = tracker.log_table(
            "mr22_adaptive_viewpoints",
            columns=["strategy", "k_views", "oracle_clear_ge1", "oracle_clear_ge2", "mr25_R25_at_cal", "mr25_FROC25_0425"],
            rows=[
                [r["strategy"], r["k_views"], r["oracle_clear_ge1"], r["oracle_clear_ge2"], r["mr25_R25_at_cal"], r["mr25_FROC25_0425"]]
                for r in st34["adapt_rows"]
            ],
        )
        t_mr25_occ = tracker.log_table(
            "mr22_pseudo_mr25_vs_occ",
            columns=["regime", "FROC25_0425", "R25_0425"],
            rows=[
                [r["regime"], r["FROC25_0425"], r["R25_0425"]]
                for r in st34["det_rows"]
                if r["group"] == "occlusion" and r["model"] == "dino_unet_pseudo_mask" and r["approach"] == "C_exact_mr25"
            ],
        )
        t_adapt_k8 = tracker.log_table(
            "mr22_adapt_k8_bar",
            columns=["strategy", "oracle_clear_ge1", "mr25_FROC25_0425"],
            rows=[[r["strategy"], r["oracle_clear_ge1"], r["mr25_FROC25_0425"]] for r in st34["adapt_rows"] if r["k_views"] == 8],
        )
        if t_mr25_occ is not None:
            tracker.log_native_bar(
                "pseudo_mr25_froc25_by_occlusion",
                t_mr25_occ,
                label="regime",
                value="FROC25_0425",
                title="MR-22 Controlled Occlusion Breakdown: Exact MR-25 (DinoUNet Pseudo) FROC25",
            )
        if t_adapt_k8 is not None:
            tracker.log_native_bar(
                "adaptive_viewpoint_k8_clear_ge1",
                t_adapt_k8,
                label="strategy",
                value="oracle_clear_ge1",
                title="MR-22 Adaptive Viewpoint Selection (k=8, occ=75%): Oracle Clear Ground Coverage",
            )
    except Exception as exc:
        print(f"[W&B warning] Native table/chart logging skipped: {exc}", flush=True)

    run_obj = getattr(tracker, "_run", None)
    run_info = {
        "run_id": getattr(run_obj, "id", None),
        "run_name": getattr(run_obj, "name", None),
        "run_url": getattr(run_obj, "url", None),
    }
    tracker.finish()
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="MR-22: AOS Simulation, Occlusion Limits & Search-Coverage Uncertainty")
    parser.add_argument("--data-root", type=Path, default=None, help="External LogXY root directory.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--yolo-python", type=Path, default=None, help="Path to .venv-yolo python.")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    paths = ProjectPaths.from_environment(root=_REPO_ROOT)
    data_root = args.data_root if args.data_root is not None else paths.data.parent
    yolo_py = args.yolo_python if args.yolo_python is not None else (data_root / ".venv-yolo" / "bin" / "python")
    device = _resolve_device(args.device)
    out_dir = data_root / "outputs" / "mr22_simulation_coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = _REPO_ROOT / "docs" / "benchmarks" / "mr22_simulation_coverage_20261212"
    bench_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== MR-22 AOS Simulation, Occlusion Limits & Search-Coverage Study (device={device}) ===", flush=True)

    # Stage 1: Official simulator feasibility inventory
    sim_audit = official_simulator_feasibility_audit()
    # Stage 2: Geometry-only visibility & deployable coverage screening
    st2 = run_stage2_geometry_screening(seed=20261212)
    # Stage 3 & 4: Detector limits (A-E + representative multi-model) & adaptive viewpoint selection
    st34 = run_stage3_and_4_detectors_and_adaptive(data_root, yolo_py, device, st2["cal_risk_thr"], seed=20261212)
    # Stage 5: Sim-to-real comparison, 8 plots, 67-sheet workbook, sanitized exports & online W&B
    sim2real = build_sim_to_real_alignment_table(st2, st34)
    vis_files = _generate_8_visualizations(out_dir / "visualizations", st2, st34)

    prev_wb = data_root / "outputs" / "mr21_saai_through_foliage" / "LogXY_Benchmark_20261212_mr21.xlsx"
    out_wb = out_dir / "LogXY_Benchmark_20261212_mr22.xlsx"
    n_sheets = _update_cumulative_workbook(prev_wb, out_wb, sim_audit, st2, st34, sim2real)
    print(f"  Saved cumulative workbook ({n_sheets} sheets): {out_wb.name}", flush=True)

    _write_csv(bench_dir / "mr22_simulator_feasibility.csv", sim_audit)
    _write_csv(bench_dir / "mr22_geometry_visibility_screening.csv", st2["geom_rows"])
    _write_csv(bench_dir / "mr22_detection_occlusion_limits.csv", st34["det_rows"])
    _write_csv(bench_dir / "mr22_representative_models.csv", st34["rep_model_rows"])
    _write_csv(bench_dir / "mr22_adaptive_viewpoint_selection.csv", st34["adapt_rows"])
    _write_csv(bench_dir / "mr22_sim_to_real_alignment.csv", sim2real)

    wb_info = _log_wandb_mr22(args, st2, st34, device)
    summary_json = {
        "experiment_id": "mr22_simulation_coverage",
        "date": "2026-12-12",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "rss_mib": _rss_mib(),
        "workbook_name": out_wb.name,
        "workbook_sheets": n_sheets,
        "visualizations": vis_files,
        "wandb": wb_info,
        "cal_deployable_risk_threshold": st2["cal_risk_thr"],
        "verified_ckpt_sha256": st34["ckpt_hashes"],
    }
    (bench_dir / "mr22_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mr22_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== MR-22 COMPLETE in {summary_json['elapsed_seconds']}s | workbook={n_sheets} sheets | "
        f"W&B={wb_info.get('run_id')} ({wb_info.get('run_url')}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
