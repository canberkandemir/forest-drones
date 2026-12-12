#!/usr/bin/env python3
"""MR-20A: Inverse Airborne Optical Sectioning (IAOS) for Moving-Person Detection.

Bounded reproduction of Nathan, Kurmi & Bimber (2022) (Drones 6(9):231,
arXiv:2207.13344, Zenodo 6966437) and downstream SAR evaluation across 6 fixed
SHA-256-verified thermal detectors (zero retraining; protected TEST untouched).

Stages:
1. Official Zenodo 6966437 (`IAOS.zip`) integrity, modality, camera-stability,
   and annotation audit (confirming 0 verified person-box annotation files).
2. Exact official IAOS reproduction on all 6 real sequences (`Figure3k_3l`,
   `Figure3n_3o`, `Figure3q_3r`, `Figure4l_4m`, `Figure5_LinearMotion`,
   `Figure5_NonlinearMotion`): manual & ROI-seeded DIRECT automatic motion
   estimation, post-integral vs. official per-frame Radon filtering, and
   lexicographic-vs-natural ordering audit.
3. Controlled sequence-disjoint synthetic thermal IAOS benchmark (4 cal + 4 eval
   sequences including moving persons, stationary persons, static/moving
   vegetation, camera jitter, and empty-scene controls) separating oracle vs.
   deployable blind motion estimation and temporal windows W in {4, 8, 16, 32}.
4. Cached inference across 6 fixed thermal detectors evaluating Methods A–E
   (including MR-25-inspired temporal consensus, rescue, and parallel stationary
   pathway), strict sequence-disjoint cal->eval calibration, and unannotated
   qualitative ROI-consistency diagnostics on real IAOS sequences.
5. Mandatory online W&B tracking (aggregate-only), 8 programmatic visualizations,
   sanitized repo JSON/CSV exports, and 57-sheet cumulative workbook update.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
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
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    SAR_FP_BUDGETS,
    _match_predictions_at_iou,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.iaos import (
    OFFICIAL_IAOS_SEQUENCES,
    audit_iaos_zip,
    build_synthetic_iaos_benchmark_suite,
    compute_roi_cnr,
    estimate_motion_blind_window,
    estimate_motion_roi_variance_official,
    fuse_temporal_detections,
    generate_synthetic_iaos_sequence,
    iaos_integrate_window,
    load_iaos_sequence_from_zip,
    motion_params_to_pixel_shift,
    radon_filter_image,
    stabilize_frames_phase_corr,
)
from forestpersons.joint_dino_unet_fcos import DinoUNetJointFCOS
from forestpersons.paths import ProjectPaths
from forestpersons.segmentation import (
    DinoUNetInspired,
    load_dino_unet_inspired,
    mask_probabilities_to_detections,
)
from scripts.evaluate_phase15_pop import load_model as load_mvr_model
from scripts.evaluate_phase15_pop import preprocess_thermal


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "dino_unet_pseudo_16c7": {
        "display": "DinoUNet Pseudo (16C.7)",
        "kind": "dino_unet",
        "rel_ckpt": "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "sha256": "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161",
        "mask_thr": 0.30,
        "min_area": 64,
        "score_agg": "p90",
        "source_thr": 0.99,
        "conf_floor": 0.50,
        "rescue_thr": 0.995,
    },
    "mr23_arm_c_pseudo": {
        "display": "MR-23 Arm C (Pseudo)",
        "kind": "mr23_arm_c",
        "rel_ckpt": "mr23_joint_dino_unet_fcos/checkpoints/arm_c_dino_unet_seg.pt",
        "sha256": "84f5fa05913a2408c13d7e24eb654b084da4543a73c62f862bba0c0a7e6c8b54",
        "mask_thr": 0.70,
        "min_area": 32,
        "score_agg": "mean",
        "source_thr": 0.96,
        "conf_floor": 0.45,
        "rescue_thr": 0.985,
    },
    "dino_unet_box_16c7": {
        "display": "DinoUNet Box (16C.7)",
        "kind": "dino_unet",
        "rel_ckpt": "phase16c6_dino_unet_thermal/dino_unet_box_mask/dino_unet_trainable.pt",
        "sha256": "4810e3633e019fa84ba8d9c1e01309258080520439a8d1ef6374d1d3ccc92b15",
        "mask_thr": 0.80,
        "min_area": 64,
        "score_agg": "mean",
        "source_thr": 0.97,
        "conf_floor": 0.50,
        "rescue_thr": 0.985,
    },
    "thermal_frozen_full_mvr": {
        "display": "Frozen Full-MVR",
        "kind": "mvr",
        "rel_ckpt": "forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt",
        "sha256": "62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650",
        "source_thr": 0.61,
        "conf_floor": 0.12,
        "rescue_thr": 0.72,
    },
    "thermal_lora_full_mvr": {
        "display": "LoRA Full-MVR",
        "kind": "mvr",
        "rel_ckpt": "forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt",
        "sha256": "1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383",
        "source_thr": 0.58,
        "conf_floor": 0.12,
        "rescue_thr": 0.70,
    },
    "thermal_yolo11s": {
        "display": "Thermal YOLO11s",
        "kind": "yolo",
        "rel_ckpt": "forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt",
        "sha256": "92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245",
        "source_thr": 0.02,
        "conf_floor": 0.005,
        "rescue_thr": 0.35,
    },
}

WINDOW_SIZES: tuple[int, ...] = (4, 8, 16, 32)
SYN_EVAL_TIMESTEPS: tuple[int, ...] = (31, 33, 35, 37, 39, 40)


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--output-dir", type=Path, default=defaults.outputs / "mr20a_iaos_moving_person")
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--iaos-zip", type=Path, default=None, help="Path to Zenodo 6966437 IAOS.zip")
    p.add_argument("--yolo-python", type=Path, default=defaults.data.parent / ".venv-yolo" / "bin" / "python")
    p.add_argument(
        "--workbook-in",
        type=Path,
        default=defaults.outputs / "mr25_geometric_multiview_detection" / "LogXY_Benchmark_20261212_mr25.xlsx",
    )
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument(
        "--reuse-aggregate",
        type=Path,
        default=None,
        help="Optional existing verified aggregate.json to re-sync tables/charts/summary to online W&B without recomputing.",
    )
    add_wandb_arguments(p)
    return p.parse_args()


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float((r if sys.platform == "darwin" else r * 1024) / (1024.0 * 1024.0))


def to_uint8_display(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def image_sharpness_metrics(img: np.ndarray) -> dict[str, float]:
    a = np.asarray(img, dtype=np.float32)
    gx = ndimage.sobel(a, axis=1)
    gy = ndimage.sobel(a, axis=0)
    ten = float(np.mean(gx * gx + gy * gy))
    return {"glv": round(float(np.var(a)), 3), "tenengrad": round(ten, 2), "std": round(float(np.std(a)), 3)}


# ---------------------------------------------------------------------------
# Cached Multi-Model Inference Across 6 Verified Fixed Thermal Checkpoints
# ---------------------------------------------------------------------------


def _serialize_preds(pmap: dict[str, list[EvaluationPrediction]]) -> dict[str, list[list[float]]]:
    return {k: [[float(x) for x in p.box] + [float(p.confidence)] for p in v] for k, v in pmap.items()}


def _deserialize_preds(raw: dict[str, list[list[float]]]) -> dict[str, list[EvaluationPrediction]]:
    return {k: [EvaluationPrediction(k, row[:4], row[4]) for row in v] for k, v in raw.items()}


@torch.no_grad()
def run_or_load_model_caches(
    *,
    images_u8: dict[str, np.ndarray],
    artifact_root: Path,
    cache_dir: Path,
    device: torch.device,
    yolo_python: Path,
) -> tuple[dict[str, dict[str, list[EvaluationPrediction]]], dict[str, dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_root = artifact_root / "outputs"
    verified_ckpts: dict[str, Path] = {}
    runtime_stats: dict[str, dict[str, Any]] = {}

    for mname, spec in MODEL_SPECS.items():
        cp = out_root / spec["rel_ckpt"]
        if not cp.is_file():
            raise FileNotFoundError(f"Missing verified checkpoint for {mname}: {cp}")
        actual = sha256_file(cp)
        if actual != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {mname}: expected {spec['sha256']}, got {actual}")
        verified_ckpts[mname] = cp
        runtime_stats[mname] = {"checkpoint_sha256": actual}

    all_keys = sorted(images_u8.keys())
    preds_all: dict[str, dict[str, list[EvaluationPrediction]]] = {}

    def _try_load(mname: str) -> bool:
        cp = cache_dir / f"{mname}.json"
        if not cp.is_file():
            return False
        pl = json.loads(cp.read_text(encoding="utf-8"))
        if set(pl.get("preds", {}).keys()) == set(all_keys):
            preds_all[mname] = _deserialize_preds(pl["preds"])
            runtime_stats[mname].update(pl["runtime"])
            print(f"  [cache hit] {mname}: {len(all_keys)} images", flush=True)
            return True
        return False

    def _store(mname: str, pmap: dict[str, list[EvaluationPrediction]], rt: dict[str, Any]) -> None:
        preds_all[mname] = pmap
        runtime_stats[mname].update(rt)
        (cache_dir / f"{mname}.json").write_text(
            json.dumps({"preds": _serialize_preds(pmap), "runtime": rt}), encoding="utf-8"
        )

    # Group A: 3 Dino U-Net models sharing ONE frozen DINOv3 ViT-S/16 pass at 256x320
    dino_models = ["dino_unet_pseudo_16c7", "mr23_arm_c_pseudo", "dino_unet_box_16c7"]
    missing_dino = [m for m in dino_models if not _try_load(m)]
    if missing_dino:
        print(f"  [infer] Shared-backbone DinoUNet decoders {missing_dino} on {len(all_keys)} images...", flush=True)
        base_model = load_dino_unet_inspired(local_files_only=True).to(device).eval()
        decoders: dict[str, tuple[str, Any]] = {}
        for m in missing_dino:
            spec = MODEL_SPECS[m]
            payload = torch.load(verified_ckpts[m], map_location="cpu", weights_only=False)
            if spec["kind"] == "dino_unet":
                mod = DinoUNetInspired(
                    base_model.backbone,
                    hidden_size=base_model.hidden_size,
                    image_mean=base_model.image_mean.view(-1).tolist(),
                    image_std=base_model.image_std.view(-1).tolist(),
                )
                state = payload["trainable_state"] if "trainable_state" in payload else payload
                mod.load_trainable_state_dict(state)
                mod.to(device).eval()
                decoders[m] = ("dino_unet", mod)
            else:
                mod = DinoUNetJointFCOS(None, enable_fcos_head=False, enable_seg_head=True)
                mod.load_state_dict(payload["trainable_state"], strict=True)
                mod.to(device).eval()
                decoders[m] = ("mr23_arm_c", mod)

        out_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {m: {} for m in missing_dino}
        t_bb = 0.0
        t_dec = {m: 0.0 for m in missing_dino}
        peak = 0
        bs = 8
        for i0 in range(0, len(all_keys), bs):
            bkeys = all_keys[i0 : i0 + bs]
            batch_np = []
            src_sizes = []
            for k in bkeys:
                arr = images_u8[k]
                src_sizes.append((arr.shape[1], arr.shape[0]))
                im = Image.fromarray(arr, mode="L").resize((320, 256), Image.Resampling.BILINEAR)
                g = np.asarray(im, dtype=np.float32) / 255.0
                batch_np.append(np.stack([g, g, g], axis=0))
            x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device=device, dtype=torch.float32)

            tb0 = time.perf_counter()
            x_norm = (x - base_model.image_mean) / base_model.image_std
            outputs = base_model.backbone(pixel_values=x_norm, output_hidden_states=True, return_dict=True)
            h_grid, w_grid = 256 // 16, 320 // 16
            n_patch = h_grid * w_grid
            grids = [
                outputs.hidden_states[li][:, -n_patch:, :]
                .transpose(1, 2)
                .reshape(len(bkeys), base_model.hidden_size, h_grid, w_grid)
                .contiguous()
                .float()
                for li in (3, 6, 9, 12)
            ]
            if device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
            t_bb += time.perf_counter() - tb0

            for m in missing_dino:
                spec = MODEL_SPECS[m]
                kind, mod = decoders[m]
                td0 = time.perf_counter()
                if kind == "dino_unet":
                    sp = mod.spatial_prior(x)
                    sem = [proj(g) for proj, g in zip(mod.semantic_projections, grids)]
                    fused = [f(s, e) for f, s, e in zip(mod.fusions, sp, sem)]
                    f4, f8, f16, f32 = mod.fapm(fused)
                    d16 = mod.decode16(f32, f16)
                    d8 = mod.decode8(d16, f8)
                    d4 = mod.decode4(d8, f4)
                    dec_full = torch.nn.functional.interpolate(d4, size=x.shape[-2:], mode="bilinear", align_corners=False)
                    logits = mod.full_resolution(dec_full)
                else:
                    logits = mod(x, raw_semantic_grids=torch.stack(grids, dim=1), run_fcos=False, run_seg=True)["seg_logits"]
                probs = torch.sigmoid(logits)[:, 0].cpu().numpy()
                if device.type == "mps":
                    torch.mps.synchronize()
                    peak = max(peak, int(torch.mps.driver_allocated_memory()))
                for bi, k in enumerate(bkeys):
                    dets = mask_probabilities_to_detections(
                        probs[bi],
                        source_size=src_sizes[bi],
                        mask_threshold=float(spec["mask_thr"]),
                        minimum_area=int(spec["min_area"]),
                        score_aggregation=str(spec["score_agg"]),
                    )
                    out_preds[m][k] = [EvaluationPrediction(k, list(d["box"]), float(d["confidence"])) for d in dets]
                t_dec[m] += time.perf_counter() - td0

        n_tot = max(len(all_keys), 1)
        for m in missing_dino:
            ms_img = ((t_bb + t_dec[m]) / n_tot) * 1000.0
            _store(
                m,
                out_preds[m],
                {
                    "num_images": n_tot,
                    "ms_per_image": round(ms_img, 3),
                    "peak_device_mib": round(peak / (1024.0 * 1024.0), 1),
                    "rss_mib": round(rss_mib(), 1),
                },
            )
            print(f"    done {m}: {ms_img:.2f} ms/img", flush=True)
        del base_model, decoders
        if device.type == "mps":
            torch.mps.empty_cache()

    # Group B: Thermal YOLO11s via isolated .venv-yolo
    if not _try_load("thermal_yolo11s"):
        print(f"  [infer] Thermal YOLO11s via isolated .venv-yolo on {len(all_keys)} images...", flush=True)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            manifest = []
            for idx, k in enumerate(all_keys):
                p_png = tdp / f"{idx:05d}.png"
                Image.fromarray(images_u8[k], mode="L").save(p_png)
                manifest.append({"key": k, "path": str(p_png)})
            man_p = tdp / "manifest.json"
            out_p = tdp / "preds.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")
            helper = """
import json, resource, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

ckpt, inp, outp, dev = sys.argv[1:5]
rows = json.loads(Path(inp).read_text(encoding="utf-8"))
model = YOLO(ckpt)
preds = {}
peak = 0
t0 = time.perf_counter()
bs = 16
for i0 in range(0, len(rows), bs):
    batch = rows[i0:i0+bs]
    imgs = [np.asarray(Image.open(r["path"]).convert("RGB")) for r in batch]
    res_list = model.predict(imgs, device=dev, imgsz=640, conf=0.001, iou=0.50, max_det=300, verbose=False, save=False)
    for r, res in zip(batch, res_list):
        preds[r["key"]] = [
            [float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])]
            for x in res.boxes.data.cpu().tolist() if int(x[5]) == 0
        ]
    if dev == "mps":
        peak = max(peak, int(torch.mps.driver_allocated_memory()))
    elif dev.startswith("cuda"):
        peak = max(peak, int(torch.cuda.max_memory_allocated()))
if dev == "mps":
    torch.mps.synchronize()
elif dev.startswith("cuda"):
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mib = (rss if sys.platform == "darwin" else rss * 1024) / (1024.0 * 1024.0)
Path(outp).write_text(json.dumps({
    "predictions": preds,
    "runtime": {
        "num_images": len(rows),
        "ms_per_image": round((elapsed / max(1, len(rows))) * 1000.0, 3),
        "peak_device_mib": round(peak / (1024.0 * 1024.0), 1),
        "rss_mib": round(rss_mib, 1),
    },
}), encoding="utf-8")
"""
            subprocess.run(
                [str(yolo_python), "-c", helper, str(verified_ckpts["thermal_yolo11s"]), str(man_p), str(out_p), str(device)],
                check=True,
            )
            pl = json.loads(out_p.read_text(encoding="utf-8"))
            _store("thermal_yolo11s", _deserialize_preds(pl["predictions"]), pl["runtime"])
            print(f"    done thermal_yolo11s: {pl['runtime']['ms_per_image']:.2f} ms/img", flush=True)

    # Group C: Thermal Frozen & LoRA Full-MVR FCOS
    for mname in ("thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
        if _try_load(mname):
            continue
        print(f"  [infer] Running {mname} on {len(all_keys)} images...", flush=True)
        _, infer = load_mvr_model(verified_ckpts[mname], device)
        pmap: dict[str, list[EvaluationPrediction]] = {}
        peak = 0
        t0 = time.perf_counter()
        for idx, k in enumerate(all_keys, start=1):
            im = Image.fromarray(images_u8[k], mode="L")
            decoded = infer(preprocess_thermal(im))
            pmap[k] = [EvaluationPrediction(k, list(d["box"]), float(d["confidence"])) for d in decoded]
            if device.type == "mps" and idx % 200 == 0:
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
                print(f"    {mname}: {idx}/{len(all_keys)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
            peak = max(peak, int(torch.mps.driver_allocated_memory()))
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
        elapsed = time.perf_counter() - t0
        rt = {
            "num_images": len(all_keys),
            "ms_per_image": round((elapsed / max(1, len(all_keys))) * 1000.0, 3),
            "peak_device_mib": round(peak / (1024.0 * 1024.0), 1),
            "rss_mib": round(rss_mib(), 1),
        }
        _store(mname, pmap, rt)
        print(f"    done {mname}: {rt['ms_per_image']:.2f} ms/img ({elapsed:.1f}s)", flush=True)

    return preds_all, runtime_stats


# ---------------------------------------------------------------------------
# SAR Evaluation Helpers (Moving vs. Stationary vs. Empty Background-Motion)
# ---------------------------------------------------------------------------


def _matched_gt_ids(
    gts: list[EvaluationGroundTruth],
    preds_by_id: dict[str, list[EvaluationPrediction]],
    img_ids: list[str],
    thr: float,
    iou_thr: float,
) -> set[tuple[str, str]]:
    gt_by = defaultdict(list)
    for g in gts:
        gt_by[g.image_id].append(g)
    matched: set[tuple[str, str]] = set()
    for iid in img_ids:
        ip = sorted([p for p in preds_by_id.get(iid, []) if p.confidence >= thr], key=lambda x: x.confidence, reverse=True)[:100]
        for _, mgt, _ in _match_predictions_at_iou(gt_by.get(iid, []), ip, iou_thr):
            if mgt is not None:
                matched.add((iid, str(mgt.annotation_id)))
    return matched


def select_cal_threshold(
    gts: list[EvaluationGroundTruth],
    preds_by_id: dict[str, list[EvaluationPrediction]],
    img_ids: list[str],
    *,
    fp_budget: float = 0.425,
    iou_thr: float = 0.25,
) -> tuple[float, float, float]:
    """Exact single-pass calibration-only threshold maximizing recall at FP/img <= fp_budget."""

    gt_by = defaultdict(list)
    for g in gts:
        gt_by[g.image_id].append(g)
    total_gt = sum(len(gt_by.get(i, [])) for i in img_ids)
    n_imgs = max(len(img_ids), 1)
    if total_gt == 0:
        return 1.0, 0.0, 0.0
    scored: list[tuple[float, int, int]] = []
    for iid in img_ids:
        ip = sorted(preds_by_id.get(iid, []), key=lambda x: x.confidence, reverse=True)[:100]
        for pred, mgt, _ in _match_predictions_at_iou(gt_by.get(iid, []), ip, iou_thr):
            is_tp = 1 if mgt is not None else 0
            scored.append((float(pred.confidence), is_tp, 1 - is_tp))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_thr, best_r, best_fp = 1.0, 0.0, 0.0
    tp_c, fp_c, i, n_s = 0, 0, 0, len(scored)
    while i < n_s:
        c = scored[i][0]
        while i < n_s and scored[i][0] == c:
            tp_c += scored[i][1]
            fp_c += scored[i][2]
            i += 1
        fp_img = fp_c / float(n_imgs)
        rec = tp_c / float(total_gt)
        if fp_img <= fp_budget + 1e-12:
            if rec > best_r + 1e-12 or (abs(rec - best_r) <= 1e-12 and fp_img < best_fp):
                best_thr, best_r, best_fp = float(c), float(rec), float(fp_img)
        else:
            break
    return best_thr, best_r, best_fp


def evaluate_syn_arm(
    *,
    records: list[dict[str, Any]],
    preds_by_id: dict[str, list[EvaluationPrediction]],
    conf_thr: float,
    ref_mov_m25: set[tuple[str, str]],
    latency_ms: float,
) -> dict[str, Any]:
    """Evaluate moving-person SAR, stationary-person recall, empty-scene FP, and temporal consistency."""

    all_ids = [r["img_id"] for r in records]
    emp_ids = [r["img_id"] for r in records if r["is_empty"]]

    mov_gts: list[EvaluationGroundTruth] = []
    stat_gts: list[EvaluationGroundTruth] = []
    all_gts: list[EvaluationGroundTruth] = []
    for r in records:
        for gi, g in enumerate(r["gts"]):
            eg = EvaluationGroundTruth(image_id=r["img_id"], annotation_id=f"{r['img_id']}_g{gi}", box=list(g["box"]))
            all_gts.append(eg)
            if g["is_moving"]:
                mov_gts.append(eg)
            else:
                stat_gts.append(eg)

    all_preds = [
        EvaluationPrediction(image_id=iid, box=list(p.box), confidence=float(p.confidence))
        for iid in all_ids
        for p in preds_by_id.get(iid, [])
    ]

    # 1. Moving-person SAR suite (excluding stationary GT boxes from FP accounting via matched-target subset,
    #    AND full-scene ALL-person SAR suite so stationary targets are never miscounted as FPs!)
    sar_all = evaluate_sar_detection_suite(all_gts, all_preds, all_ids, confidence_threshold=conf_thr)

    # Moving-only SAR (mask out predictions matching stationary GT at IoU>=0.25 so stationary detections don't penalize moving FROC)
    stat_by = defaultdict(list)
    for g in stat_gts:
        stat_by[g.image_id].append(g)
    preds_for_moving: list[EvaluationPrediction] = []
    for iid in all_ids:
        for p in preds_by_id.get(iid, []):
            if any(box_iou(p.box, sg.box) >= 0.25 for sg in stat_by.get(iid, [])):
                continue
            preds_for_moving.append(EvaluationPrediction(iid, list(p.box), float(p.confidence)))
    sar_mov = evaluate_sar_detection_suite(mov_gts, preds_for_moving, all_ids, confidence_threshold=conf_thr)

    # Stationary-only recall at IoU25 & IoU50 (at exact operating threshold conf_thr)
    stat_m25 = _matched_gt_ids(stat_gts, preds_by_id, all_ids, conf_thr, 0.25)
    stat_m50 = _matched_gt_ids(stat_gts, preds_by_id, all_ids, conf_thr, 0.50)
    stat_r25 = len(stat_m25) / max(len(stat_gts), 1)
    stat_r50 = len(stat_m50) / max(len(stat_gts), 1)

    # Moving recovered / lost TPs vs single-frame baseline
    mov_m25 = _matched_gt_ids(mov_gts, preds_by_id, all_ids, conf_thr, 0.25)
    rec25 = len(mov_m25 - ref_mov_m25)
    lost25 = len(ref_mov_m25 - mov_m25)

    # Empty-scene background-motion FP/image
    emp_fp = sum(sum(1 for p in preds_by_id.get(eid, []) if p.confidence >= conf_thr) for eid in emp_ids) / max(len(emp_ids), 1)

    # Temporal detection consistency across consecutive eval frames within each positive sequence
    by_seq = defaultdict(list)
    for r in records:
        if not r["is_empty"]:
            by_seq[r["seq_id"]].append(r)
    consec_pairs, consec_hits = 0, 0
    for sid, srows in by_seq.items():
        srows_sorted = sorted(srows, key=lambda x: x["t"])
        flags = [any(iid == r["img_id"] for iid, _ in mov_m25) for r in srows_sorted]
        for a, b in zip(flags[:-1], flags[1:]):
            consec_pairs += 1
            if a and b:
                consec_hits += 1
    temp_cons = consec_hits / max(consec_pairs, 1)

    op25 = sar_mov["operating_by_iou"]["iou25"]
    op50 = sar_mov["operating_by_iou"]["iou50"]
    ctr25 = op25.get("center_error_px_mean")
    ctr25_val = round(float(ctr25), 2) if (ctr25 is not None and math.isfinite(float(ctr25))) else None
    return {
        "conf_thr": round(conf_thr, 4),
        "latency_ms": round(latency_ms, 2),
        "mov_AP": round(float(sar_mov["coco_standard"]["AP"]), 4),
        "mov_AP25": round(float(sar_mov["ap_by_iou"]["AP25"]), 4),
        "mov_AP50": round(float(sar_mov["ap_by_iou"]["AP50"]), 4),
        "mov_AP75": round(float(sar_mov["ap_by_iou"]["AP75"]), 4),
        "mov_R25": round(float(op25["recall"]), 4),
        "mov_P25": round(float(op25["precision"]), 4),
        "mov_FP25_img": round(float(op25["fp_per_image"]), 3),
        "mov_R50": round(float(op50["recall"]), 4),
        "mov_FP50_img": round(float(op50["fp_per_image"]), 3),
        "mov_FROC25_030": round(float(sar_mov["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.3"]), 4),
        "mov_FROC25_0425": round(float(sar_mov["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
        "mov_FROC50_0425": round(float(sar_mov["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.425"]), 4),
        "all_FROC25_0425": round(float(sar_all["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
        "stat_R25": round(float(stat_r25), 4),
        "stat_R50": round(float(stat_r50), 4),
        "empty_FP_img": round(float(emp_fp), 3),
        "mov_ctr_err25_px": ctr25_val,
        "temp_consistency": round(float(temp_cons), 4),
        "mov_rec25": int(rec25),
        "mov_lost25": int(lost25),
        "mov_net25": int(rec25 - lost25),
    }


# ---------------------------------------------------------------------------
# Visualizations (8 Local Programmatic Charts) & 57-Sheet Workbook
# ---------------------------------------------------------------------------


def generate_visualizations(
    *,
    vis_dir: Path,
    real_vis_bundle: dict[str, Any],
    real_diag_rows: list[dict[str, Any]],
    syn_motion_rows: list[dict[str, Any]],
    syn_eval_rows: list[dict[str, Any]],
    syn_qual_bundle: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. Real IAOS reproduction (Fig 3k, Fig 4l, Fig 5 Linear & Nonlinear): Single vs Avg vs IAOS vs Radon
    fig, axes = plt.subplots(3, 4, figsize=(16, 11.5))
    seqs_show = ["Figure3k_3l", "Figure5_LinearMotion", "Figure5_NonlinearMotion"]
    cols_show = [("A_single", "A: Single Frame"), ("B_temp_avg", "B: Uncomp. Temp Avg"), ("C_iaos", "C: Motion-Comp. IAOS"), ("D_radon_post", "D: IAOS + Radon Filter")]
    for r_i, sname in enumerate(seqs_show):
        bundle = real_vis_bundle[sname]
        for c_i, (ck, title) in enumerate(cols_show):
            ax = axes[r_i, c_i]
            ax.imshow(bundle[ck], cmap="inferno")
            if bundle.get("roi") is not None:
                x1, y1, x2, y2 = bundle["roi"]
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="lime", fc="none"))
            if r_i == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(sname, fontsize=9.5, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("MR-20A: Official IAOS Reproduction on Zenodo 6966437 Real Thermal Sequences", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = vis_dir / "01_real_iaos_reproduction_fig3_fig4_fig5.png"
    fig.savefig(p1, dpi=150); plt.close(fig); created.append(p1.name)

    # 2. Real IAOS tracked-ROI diagnostics (Figure5 Linear & Nonlinear)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    models_ord = list(MODEL_SPECS.keys())
    short_m = [MODEL_SPECS[m]["display"].replace(" (16C.7)", "").replace(" (Pseudo)", "") for m in models_ord]
    x = np.arange(len(models_ord))
    for ax_i, sname in enumerate(["Figure5_LinearMotion", "Figure5_NonlinearMotion"]):
        ax = axes[ax_i]
        for j, (arm, lbl, col) in enumerate([
            ("A_single", "A: Single", "#7f7f7f"),
            ("B_temp_avg_W16", "B: Temp Avg W16", "#ff7f0e"),
            ("C_iaos_roi_W16", "C: IAOS W16", "#1f77b4"),
            ("D_radon_roi_W16", "D: IAOS+Radon W16", "#2ca02c"),
            ("E_dual_W16", "E: Dual Fusion W16", "#d62728"),
        ]):
            vals = [next((float(r["roi_hit_rate"]) for r in real_diag_rows if r["sequence"] == sname and r["model"] == m and r["arm"] == arm), 0.0) for m in models_ord]
            ax.bar(x + (j - 2) * 0.16, vals, 0.16, label=lbl, color=col, alpha=0.9)
        ax.set_xticks(x); ax.set_xticklabels(short_m, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.08); ax.set_ylabel("Tracked-ROI Detection Hit Rate (Unannotated Diag.)")
        ax.set_title(f"Real {sname}: Tracked-ROI Hit Rate (No Box GT)", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        if ax_i == 0:
            ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = vis_dir / "02_real_iaos_motion_estimation_and_roi_diagnostics.png"
    fig.savefig(p2, dpi=150); plt.close(fig); created.append(p2.name)

    # 3. Synthetic blind motion estimation error across regimes (W=16)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    m16 = [r for r in syn_motion_rows if int(r["W"]) == 16]
    s_labels = [r["seq_id"].replace("syn_", "") for r in m16]
    sx = np.arange(len(s_labels))
    axes[0].bar(sx, [float(r["vel_err_px_frame"]) for r in m16], color=["#d62728" if r["is_empty"] else "#1f77b4" for r in m16], alpha=0.9)
    axes[0].set_xticks(sx); axes[0].set_xticklabels(s_labels, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("Velocity Error (px / frame)")
    axes[0].set_title("Blind Deployable Motion Estimation Error (W=16)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(sx, [float(r["motion_snr"]) for r in m16], color=["#d62728" if r["is_empty"] else "#2ca02c" for r in m16], alpha=0.9)
    axes[1].axhline(0.35, color="black", ls="--", lw=1.2, label="Moving-gate SNR=0.35")
    axes[1].set_xticks(sx); axes[1].set_xticklabels(s_labels, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Residual Shift-and-Stack SNR")
    axes[1].set_title("Motion SNR: Positive Moving vs. Empty Wind+Jitter Controls", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend()
    fig.tight_layout()
    p3 = vis_dir / "03_synthetic_motion_estimation_success_and_failure.png"
    fig.savefig(p3, dpi=150); plt.close(fig); created.append(p3.name)

    # 4. Methods A–E Moving FROC25 vs Stationary R25 across all 6 detectors (held-out eval split, W=16)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    comp_arms = [
        ("A_single", "A: Single", "#7f7f7f"),
        ("B_temp_avg_W16", "B: Temp Avg", "#ff7f0e"),
        ("C_iaos_oracle_W16", "C: IAOS Oracle", "#1f77b4"),
        ("C_iaos_blind_W16", "C: IAOS Blind", "#6baed6"),
        ("D_radon_oracle_W16", "D: Radon Oracle", "#2ca02c"),
        ("E3_temp_dual_oracle_W16", "E3: Dual Oracle", "#d62728"),
        ("E4_temp_dual_blind_W16", "E4: Dual Blind", "#9467bd"),
    ]
    w_bar = 0.115
    for ax_i, (metric, ylabel, title) in enumerate([
        ("mov_FROC25_0425", "Moving-Person FROC25 @ 0.425 FP/img", "Held-Out Eval: Moving-Person SAR FROC25 (W=16)"),
        ("stat_R25", "Stationary-Person Recall@IoU25 (Cal-Locked)", "Held-Out Eval: Stationary-Person Recall (IAOS Failure vs. Dual Rescue)"),
    ]):
        ax = axes[ax_i]
        for j, (aid, lbl, col) in enumerate(comp_arms):
            vals = [next((float(r[metric]) for r in syn_eval_rows if r["split"] == "eval_cal_locked" and r["model"] == m and r["arm"] == aid), 0.0) for m in models_ord]
            ax.bar(x + (j - 3) * w_bar, vals, w_bar, label=lbl, color=col, alpha=0.9)
        ax.set_xticks(x); ax.set_xticklabels(short_m, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.08); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        if ax_i == 0:
            ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    p4 = vis_dir / "04_methods_A_to_E_moving_vs_stationary_sar.png"
    fig.savefig(p4, dpi=150); plt.close(fig); created.append(p4.name)

    # 5. Recall & Empty FP vs Temporal Window W in {1, 4, 8, 16, 32} (top 2 detectors)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    ws = [1, 4, 8, 16, 32]
    for ax_i, m in enumerate(["dino_unet_pseudo_16c7", "thermal_yolo11s"]):
        ax = axes[ax_i]
        a_val = next((float(r["mov_FROC25_0425"]) for r in syn_eval_rows if r["split"] == "eval_cal_locked" and r["model"] == m and r["arm"] == "A_single"), 0.0)
        for pref, lbl, col, mk in [
            ("B_temp_avg", "B: Temp Avg", "#ff7f0e", "s"),
            ("C_iaos_oracle", "C: IAOS Oracle", "#1f77b4", "o"),
            ("D_radon_oracle", "D: IAOS+Radon", "#2ca02c", "^"),
            ("E3_temp_dual_oracle", "E3: Temporal Dual", "#d62728", "D"),
        ]:
            ys = [a_val] + [next((float(r["mov_FROC25_0425"]) for r in syn_eval_rows if r["split"] == "eval_cal_locked" and r["model"] == m and r["arm"] == f"{pref}_W{w}"), 0.0) for w in WINDOW_SIZES]
            ax.plot(ws, ys, marker=mk, lw=2.0, label=lbl, color=col)
        ax.set_xticks(ws); ax.set_xlabel("Temporal Window Length W (frames)")
        ax.set_ylim(-0.02, 1.06); ax.set_ylabel("Moving-Person FROC25 @ 0.425 FP/img")
        ax.set_title(f"{MODEL_SPECS[m]['display']}: Moving Recall vs. Window W", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    p5 = vis_dir / "05_recall_and_fp_vs_temporal_window_W.png"
    fig.savefig(p5, dpi=150); plt.close(fig); created.append(p5.name)

    # 6. Stationary-person failure & dual-pathway rescue visual + bar
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    qb = syn_qual_bundle
    for ax_i, (k_img, k_det, ttl) in enumerate([
        ("img_single", "det_single", "A: Single Frame (Moving Occluded, Stationary Visible)"),
        ("img_iaos", "det_iaos", "C: IAOS W16 (Moving Revealed, Stationary Smeared!)"),
        ("img_single", "det_dual", "E3: Dual Temporal Fusion (BOTH Moving & Stationary Detected)"),
    ]):
        ax = axes[ax_i]
        ax.imshow(qb[k_img], cmap="inferno")
        for g in qb["gts"]:
            x1, y1, x2, y2 = g["box"]
            ec = "lime" if g["is_moving"] else "cyan"
            lbl = "GT Mov" if g["is_moving"] else "GT Stat"
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.8, ec=ec, fc="none", ls="--"))
            ax.text(x1, max(8, y1 - 4), lbl, color=ec, fontsize=7.5, fontweight="bold")
        for box, sc in qb[k_det][:6]:
            x1, y1, x2, y2 = box
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="yellow", fc="none"))
            ax.text(x1, min(504, y2 + 10), f"{sc:.2f}", color="yellow", fontsize=7.5)
        ax.set_title(ttl, fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    p6 = vis_dir / "06_stationary_person_failure_and_dual_pathway_rescue.png"
    fig.savefig(p6, dpi=150); plt.close(fig); created.append(p6.name)

    # 7. Qualitative detections before/after IAOS + Radon (real Figure5_LinearMotion + synthetic)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    rb = real_vis_bundle["Figure5_LinearMotion"]
    for c_i, (ik, dk, ttl) in enumerate([
        ("A_single", "det_single", "Real Fig5 Linear — A: Single Frame"),
        ("C_iaos", "det_iaos", "Real Fig5 Linear — C: IAOS W16"),
        ("D_radon_post", "det_radon", "Real Fig5 Linear — D: IAOS + Radon W16"),
    ]):
        ax = axes[0, c_i]
        ax.imshow(rb[ik], cmap="inferno")
        x1, y1, x2, y2 = rb["roi"]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="lime", fc="none", ls="--"))
        for box, sc in rb.get(dk, [])[:6]:
            bx1, by1, bx2, by2 = box
            ax.add_patch(patches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1, lw=1.5, ec="yellow", fc="none"))
        ax.set_title(ttl, fontsize=9.5, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    for c_i, (ik, dk, ttl) in enumerate([
        ("img_single", "det_single", "Synthetic Eval — A: Single Frame"),
        ("img_iaos", "det_iaos", "Synthetic Eval — C: IAOS W16"),
        ("img_radon", "det_radon", "Synthetic Eval — D: IAOS + Radon W16"),
    ]):
        ax = axes[1, c_i]
        ax.imshow(qb[ik], cmap="inferno")
        for g in qb["gts"]:
            x1, y1, x2, y2 = g["box"]
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec=("lime" if g["is_moving"] else "cyan"), fc="none", ls="--"))
        for box, sc in qb[dk][:6]:
            bx1, by1, bx2, by2 = box
            ax.add_patch(patches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1, lw=1.5, ec="yellow", fc="none"))
        ax.set_title(ttl, fontsize=9.5, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    p7 = vis_dir / "07_qualitative_detections_before_and_after_iaos.png"
    fig.savefig(p7, dpi=150); plt.close(fig); created.append(p7.name)

    # 8. Runtime vs Detection Performance Pareto
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    colors = {
        "dino_unet_pseudo_16c7": "#1f77b4",
        "mr23_arm_c_pseudo": "#17becf",
        "dino_unet_box_16c7": "#9467bd",
        "thermal_frozen_full_mvr": "#8c564b",
        "thermal_lora_full_mvr": "#ff7f0e",
        "thermal_yolo11s": "#2ca02c",
    }
    markers = {"A_single": "o", "C_iaos_oracle_W16": "^", "D_radon_oracle_W16": "s", "E3_temp_dual_oracle_W16": "D"}
    for r in syn_eval_rows:
        if r["split"] != "eval_cal_locked" or r["arm"] not in markers:
            continue
        ax.scatter(
            float(r["latency_ms"]),
            float(r["all_FROC25_0425"]),
            c=colors[r["model"]],
            marker=markers[r["arm"]],
            s=85,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.5,
        )
    # Legend entries for models & arms
    for m, col in colors.items():
        ax.scatter([], [], c=col, marker="o", s=70, label=MODEL_SPECS[m]["display"])
    for a, mk in markers.items():
        ax.scatter([], [], c="gray", marker=mk, s=70, label=a)
    ax.set_xscale("log")
    ax.set_xlabel("Processing + Detection Latency per Frame (ms, log scale)")
    ax.set_ylabel("All-Person (Moving + Stationary) FROC25 @ 0.425 FP/img")
    ax.set_title("MR-20A: Runtime vs. Combined Moving+Stationary SAR Performance", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    fig.tight_layout()
    p8 = vis_dir / "08_runtime_vs_sar_performance.png"
    fig.savefig(p8, dpi=150); plt.close(fig); created.append(p8.name)

    return created


def update_workbook(
    *,
    wb_in: Path,
    wb_out: Path,
    syn_eval_rows: list[dict[str, Any]],
    real_repro_rows: list[dict[str, Any]],
    real_diag_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(wb_in)
    hfill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    hfont = Font(color="FFFFFF", bold=True)

    for sh in ("MR20A Syn_Methods_W_SAR", "MR20A Real_Audit_Diag"):
        if sh in wb.sheetnames:
            del wb[sh]

    ws1 = wb.create_sheet("MR20A Syn_Methods_W_SAR")
    if syn_eval_rows:
        cols = list(syn_eval_rows[0].keys())
        ws1.append(cols)
        for c in ws1[1]:
            c.fill = hfill; c.font = hfont
        for r in syn_eval_rows:
            ws1.append([r.get(k) for k in cols])

    ws2 = wb.create_sheet("MR20A Real_Audit_Diag")
    if real_repro_rows:
        c2 = list(real_repro_rows[0].keys())
        ws2.append(c2)
        for c in ws2[1]:
            c.fill = hfill; c.font = hfont
        for r in real_repro_rows:
            ws2.append([r.get(k) for k in c2])
    ws2.append([])
    if real_diag_rows:
        sr = ws2.max_row + 1
        c3 = list(real_diag_rows[0].keys())
        ws2.append(c3)
        for c in ws2[sr]:
            c.fill = hfill; c.font = hfont
        for r in real_diag_rows:
            ws2.append([r.get(k) for k in c3])

    wb_out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(wb_out)
    n_sheets = len(wb.sheetnames)
    wb.close()
    return n_sheets


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("MR-20A requires mandatory online W&B tracking (--wandb-mode online).")

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    art = args.artifact_root
    iaos_zip = args.iaos_zip or (art / "data" / "iaos" / "IAOS.zip")
    if not iaos_zip.is_file():
        raise FileNotFoundError(f"Missing Zenodo 6966437 IAOS.zip at {iaos_zip}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output_dir / "visualizations"
    cache_dir = args.output_dir / "pred_cache"

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="mr20a_iaos_moving_person",
            group="mr20a_iaos_moving_person",
            phase="mr20a",
            tags=("mr20a", "iaos", "temporal", "radon", "sar", "iou25"),
        ),
        config={
            "phase": "MR-20A",
            "device": str(device),
            "retraining_performed": False,
            "protected_test_excluded": True,
            "window_sizes": list(WINDOW_SIZES),
            "models": list(MODEL_SPECS.keys()),
        },
        job_type="evaluation",
    )

    try:
        if args.reuse_aggregate is not None:
            prev = json.loads(args.reuse_aggregate.read_text(encoding="utf-8"))
            syn_eval_rows = prev["synthetic_sar_rows"]
            syn_motion_rows = prev["synthetic_motion_rows"]
            real_repro_rows = prev["real_reproduction_rows"]
            real_diag_rows = prev["real_roi_diagnostic_rows"]
            audit = prev["iaos_archive_audit"]
            n_sheets = int(prev["workbook_sheets"])
            aggregate = dict(prev)
            aggregate["wandb"] = {"run_id": tracker.run_id, "run_url": tracker.run_url}
            bench_dir = args.repo_root / "docs" / "benchmarks"
            for dest in (args.output_dir / "aggregate.json", bench_dir / "mr20a_iaos_moving_person_2026-12-12.json"):
                dest.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

            t_syn = tracker.log_table("mr20a_synthetic_sar", columns=list(syn_eval_rows[0].keys()), rows=[[r[k] for k in syn_eval_rows[0].keys()] for r in syn_eval_rows])
            t_mot = tracker.log_table("mr20a_synthetic_motion", columns=list(syn_motion_rows[0].keys()), rows=[[r[k] for k in syn_motion_rows[0].keys()] for r in syn_motion_rows])
            t_real = tracker.log_table("mr20a_real_reproduction", columns=list(real_repro_rows[0].keys()), rows=[[r[k] for k in real_repro_rows[0].keys()] for r in real_repro_rows])
            t_diag = tracker.log_table("mr20a_real_roi_diagnostics", columns=list(real_diag_rows[0].keys()), rows=[[r[k] for k in real_diag_rows[0].keys()] for r in real_diag_rows])
            tracker.log_native_bar("mr20a_syn_mov_froc25", t_syn, label="arm", value="mov_FROC25_0425", title="MR-20A Synthetic Moving-Person FROC25 @ 0.425 FP/img")
            tracker.log_native_bar("mr20a_syn_stat_r25", t_syn, label="arm", value="stat_R25", title="MR-20A Synthetic Stationary-Person Recall@IoU25")
            tracker.log_native_bar("mr20a_syn_motion_err", t_mot, label="seq_id", value="vel_err_px_frame", title="MR-20A Blind Motion Estimation Error (px/frame)")
            tracker.log_native_bar("mr20a_real_roi_hit", t_diag, label="arm", value="roi_hit_rate", title="MR-20A Real Figure5 Tracked-ROI Hit Rate (Unannotated Diag.)")
            summary_metrics = {
                "runtime_seconds": aggregate["runtime_seconds"],
                "real_sequences": audit["num_sequences"],
                "real_total_images": audit["total_images"],
                "workbook_sheets": n_sheets,
            }
            for m in ("dino_unet_pseudo_16c7", "mr23_arm_c_pseudo", "thermal_yolo11s", "thermal_lora_full_mvr"):
                short = m.replace("dino_unet_pseudo_16c7", "dino_pseudo").replace("mr23_arm_c_pseudo", "arm_c").replace("thermal_yolo11s", "yolo").replace("thermal_lora_full_mvr", "lora")
                for a_k, lbl in [("A_single", "A"), ("B_temp_avg_W16", "B_W16"), ("C_iaos_oracle_W16", "C_orac_W16"), ("C_iaos_blind_W16", "C_blind_W16"), ("D_radon_oracle_W16", "D_orac_W16"), ("D_radon_oracle_W32", "D_orac_W32"), ("E3_temp_dual_oracle_W16", "E3_dual_W16")]:
                    hit = next((r for r in syn_eval_rows if r["split"] == "eval_cal_locked" and r["model"] == m and r["arm"] == a_k), None)
                    if hit:
                        summary_metrics[f"{short}/{lbl}_mov_FROC25"] = hit["mov_FROC25_0425"]
                        summary_metrics[f"{short}/{lbl}_stat_R25"] = hit["stat_R25"]
            tracker.update_summary(summary_metrics)
            print(f"[MR-20A] REUSE-SYNC COMPLETE | {n_sheets} workbook sheets | W&B: {tracker.run_url}", flush=True)
            return

        # Stage 1: Official IAOS dataset & archive audit
        print("[1/5] Auditing official Zenodo 6966437 IAOS.zip...", flush=True)
        audit = audit_iaos_zip(iaos_zip)
        print(
            f"  Verified {audit['archive_name']} ({audit['size_bytes']} B, MD5 {audit['md5']}, CRC={audit['crc_ok']}), "
            f"{audit['num_sequences']} sequences / {audit['total_images']} images, verified_box_gt={audit['verified_person_box_annotations_available']}",
            flush=True,
        )

        # Stage 2: Official IAOS reproduction on all 6 real sequences
        print("[2/5] Reproducing official IAOS pipeline on all 6 real Zenodo 6966437 sequences...", flush=True)
        real_repro_rows: list[dict[str, Any]] = []
        real_vis_bundle: dict[str, Any] = {}
        images_u8: dict[str, np.ndarray] = {}
        real_eval_meta: dict[str, dict[str, Any]] = {}

        # 2a. Manual-parameter sequences (Figure3k_3l, Figure3n_3o, Figure3q_3r, Figure4l_4m)
        for sname in ("Figure3k_3l", "Figure3n_3o", "Figure3q_3r", "Figure4l_4m"):
            meta = OFFICIAL_IAOS_SEQUENCES[sname]
            frames_nat, _ = load_iaos_sequence_from_zip(iaos_zip, sname, sort_mode="natural")
            frames_lex, _ = load_iaos_sequence_from_zip(iaos_zip, sname, sort_mode="lexicographic")
            dx, dy = motion_params_to_pixel_shift(
                meta["motion_angle_deg"],
                meta["speed_mps"],
                fps=meta["fps"],
                drone_height_m=meta["drone_height_m"],
                fov_deg=meta["fov_deg"],
                resolution=meta["resolution"],
            )
            shifts = [(0.0, 0.0)] + [(dx, dy)] * (len(frames_nat) - 1)
            angs = [float(meta["motion_angle_deg"])] * len(frames_nat)
            zero_s = [(0.0, 0.0)] * len(frames_nat)

            a_single = frames_nat[-1]
            b_avg = iaos_integrate_window(frames_nat, zero_s, radon_mode="none")
            tc0 = time.perf_counter()
            c_iaos = iaos_integrate_window(frames_nat, shifts, radon_mode="none")
            t_iaos_ms = (time.perf_counter() - tc0) * 1000.0
            c_iaos_lex = iaos_integrate_window(frames_lex, shifts, radon_mode="none")

            # Downsample 1024->512 for fast Radon reproduction while preserving exact 512x512 on Fig5
            c_512 = np.asarray(Image.fromarray(to_uint8_display(c_iaos), mode="L").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32)
            tr0 = time.perf_counter()
            d_radon_post = radon_filter_image(c_512, meta["motion_angle_deg"], half_width_deg=10.0)
            t_radon_post_ms = (time.perf_counter() - tr0) * 1000.0

            # Exact official per-frame Radon comparison on 512x512 frames
            frames_512 = [
                np.asarray(Image.fromarray(to_uint8_display(f), mode="L").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32)
                for f in frames_nat
            ]
            shifts_512 = [(0.0, 0.0)] + [(dx * 0.5, dy * 0.5)] * (len(frames_512) - 1)
            tr1 = time.perf_counter()
            d_radon_off = iaos_integrate_window(frames_512, shifts_512, radon_mode="per_frame_official", motion_angles_deg=angs)
            t_radon_off_ms = (time.perf_counter() - tr1) * 1000.0

            ssim_post_vs_off = float(ssim(d_radon_post, d_radon_off, data_range=255.0))
            ssim_nat_vs_lex = float(ssim(c_iaos, c_iaos_lex, data_range=255.0))
            real_repro_rows.append({
                "sequence": sname,
                "mode": "manual",
                "num_frames": len(frames_nat),
                "step_dx_px": round(dx, 3),
                "step_dy_px": round(dy, 3),
                "single_glv": image_sharpness_metrics(a_single)["glv"],
                "avg_glv": image_sharpness_metrics(b_avg)["glv"],
                "iaos_glv": image_sharpness_metrics(c_iaos)["glv"],
                "radon_post_glv": image_sharpness_metrics(d_radon_post)["glv"],
                "roi_cnr_single": None,
                "roi_cnr_avg": None,
                "roi_cnr_iaos": None,
                "roi_cnr_radon": None,
                "ssim_radon_post_vs_official": round(ssim_post_vs_off, 4),
                "ssim_natural_vs_lex_bug": round(ssim_nat_vs_lex, 4),
                "iaos_ms": round(t_iaos_ms, 2),
                "radon_post_ms": round(t_radon_post_ms, 2),
                "radon_official_perframe_ms": round(t_radon_off_ms, 2),
            })
            if sname == "Figure3k_3l":
                real_vis_bundle[sname] = {
                    "A_single": to_uint8_display(a_single),
                    "B_temp_avg": to_uint8_display(b_avg),
                    "C_iaos": to_uint8_display(c_iaos),
                    "D_radon_post": to_uint8_display(d_radon_post),
                    "roi": None,
                }
            # Queue final 512x512 frames for detector diagnostics
            for tag, im_arr in [("A_single", frames_512[-1]), ("B_temp_avg", iaos_integrate_window(frames_512, zero_s)), ("C_iaos", c_512), ("D_radon_post", d_radon_post)]:
                images_u8[f"real:{sname}:{tag}"] = to_uint8_display(im_arr)

        # 2b. Automatic tracking sequences (Figure5_LinearMotion & Figure5_NonlinearMotion)
        for sname in ("Figure5_LinearMotion", "Figure5_NonlinearMotion"):
            meta = OFFICIAL_IAOS_SEQUENCES[sname]
            frames, _ = load_iaos_sequence_from_zip(iaos_zip, sname, sort_mode="natural")
            t_opt0 = time.perf_counter()
            roi_res = estimate_motion_roi_variance_official(
                frames,
                meta["initial_roi_xyxy"],
                fps=meta["fps"],
                drone_height_m=meta["drone_height_m"],
                fov_deg=meta["fov_deg"],
                max_speed_mps=3.0,
                max_eval=260,
                window_size=16,
            )
            t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0
            shifts = roi_res["shifts_xy"]
            rois = roi_res["rois_xyxy"]
            angs = [p[0] for p in roi_res["params_ang_spd"]]

            # Also evaluate blind (ROI-free) motion estimation on last W=16 window
            t_bl0 = time.perf_counter()
            blind_last = estimate_motion_blind_window(
                frames[-16:], fps=meta["fps"], drone_height_m=meta["drone_height_m"], fov_deg=meta["fov_deg"], stabilize_camera=False
            )
            t_bl_ms = (time.perf_counter() - t_bl0) * 1000.0

            # Sample 10 evenly spaced evaluation timestamps in [15 .. len-1] for W=16 diagnostics
            eval_ts = sorted({int(round(v)) for v in np.linspace(15, len(frames) - 1, 10)})
            cnr_s, cnr_b, cnr_c, cnr_d = [], [], [], []
            for idx_f, fr in enumerate(frames):
                images_u8[f"real:{sname}:raw:{idx_f:03d}"] = to_uint8_display(fr)

            tr_p_tot = 0.0
            for t_idx in eval_ts:
                win_f = frames[t_idx - 15 : t_idx + 1]
                win_s = [(0.0, 0.0)] + shifts[t_idx - 14 : t_idx + 1]
                win_a = angs[t_idx - 15 : t_idx + 1]
                win_z = [(0.0, 0.0)] * 16
                im_b = iaos_integrate_window(win_f, win_z, radon_mode="none")
                im_c = iaos_integrate_window(win_f, win_s, radon_mode="none")
                tr0 = time.perf_counter()
                im_d = iaos_integrate_window(win_f, win_s, radon_mode="post_integral", motion_angles_deg=win_a)
                tr_p_tot += (time.perf_counter() - tr0) * 1000.0

                images_u8[f"real:{sname}:B_temp_avg_W16:{t_idx:03d}"] = to_uint8_display(im_b)
                images_u8[f"real:{sname}:C_iaos_roi_W16:{t_idx:03d}"] = to_uint8_display(im_c)
                images_u8[f"real:{sname}:D_radon_roi_W16:{t_idx:03d}"] = to_uint8_display(im_d)

                roi_t = rois[t_idx]
                cnr_s.append(compute_roi_cnr(frames[t_idx], roi_t)["cnr"])
                cnr_b.append(compute_roi_cnr(im_b, roi_t)["cnr"])
                cnr_c.append(compute_roi_cnr(im_c, roi_t)["cnr"])
                cnr_d.append(compute_roi_cnr(im_d, roi_t)["cnr"])
                if t_idx == eval_ts[-1]:
                    # Compare post_integral vs official per_frame Radon on last frame
                    d_off = iaos_integrate_window(win_f, win_s, radon_mode="per_frame_official", motion_angles_deg=win_a)
                    ssim_po = float(ssim(im_d, d_off, data_range=255.0))
                    real_vis_bundle[sname] = {
                        "A_single": to_uint8_display(frames[t_idx]),
                        "B_temp_avg": to_uint8_display(im_b),
                        "C_iaos": to_uint8_display(im_c),
                        "D_radon_post": to_uint8_display(im_d),
                        "roi": roi_t,
                        "last_t": t_idx,
                    }

            real_eval_meta[sname] = {
                "eval_ts": eval_ts,
                "shifts": shifts,
                "rois": rois,
                "blind_last": blind_last,
                "roi_opt_ms_per_frame": round(t_opt_ms / max(1, len(frames) - 1), 2),
                "blind_ms_per_window": round(t_bl_ms, 2),
                "radon_post_ms": round(tr_p_tot / max(1, len(eval_ts)), 2),
            }
            real_repro_rows.append({
                "sequence": sname,
                "mode": "automatic_roi_direct",
                "num_frames": len(frames),
                "step_dx_px": round(float(np.mean([s[0] for s in shifts[1:]])), 3),
                "step_dy_px": round(float(np.mean([s[1] for s in shifts[1:]])), 3),
                "single_glv": image_sharpness_metrics(frames[-1])["glv"],
                "avg_glv": image_sharpness_metrics(real_vis_bundle[sname]["B_temp_avg"])["glv"],
                "iaos_glv": image_sharpness_metrics(real_vis_bundle[sname]["C_iaos"])["glv"],
                "radon_post_glv": image_sharpness_metrics(real_vis_bundle[sname]["D_radon_post"])["glv"],
                "roi_cnr_single": round(float(np.mean(cnr_s)), 3),
                "roi_cnr_avg": round(float(np.mean(cnr_b)), 3),
                "roi_cnr_iaos": round(float(np.mean(cnr_c)), 3),
                "roi_cnr_radon": round(float(np.mean(cnr_d)), 3),
                "ssim_radon_post_vs_official": round(ssim_po, 4),
                "ssim_natural_vs_lex_bug": 1.0,
                "iaos_ms": round(t_opt_ms / max(1, len(frames) - 1), 2),
                "radon_post_ms": round(tr_p_tot / max(1, len(eval_ts)), 2),
                "radon_official_perframe_ms": None,
            })
            print(
                f"  Real {sname}: ROI-DIRECT CNR single={np.mean(cnr_s):.2f} avg={np.mean(cnr_b):.2f} "
                f"IAOS={np.mean(cnr_c):.2f} Radon={np.mean(cnr_d):.2f} | blind_est=({blind_last['dx_px']},{blind_last['dy_px']}) SNR={blind_last['motion_snr']}",
                flush=True,
            )

        # Stage 3: Build controlled synthetic thermal IAOS benchmark (8 sequence-disjoint 41-frame sequences)
        print("[3/5] Generating controlled synthetic thermal IAOS suite (4 cal + 4 eval sequences)...", flush=True)
        syn_suite = [
            generate_synthetic_iaos_sequence(num_frames=41, seed=20261212, **sp)
            for sp in [
                dict(seq_id="syn_cal_linear_occ60", split="cal", occlusion_density=0.60, moving_speed_mps=0.85, moving_angle_deg=20.0, moving_vegetation_amp_px=0.0, camera_jitter_sigma_px=0.0),
                dict(seq_id="syn_cal_diag_occ70_wind", split="cal", occlusion_density=0.70, moving_speed_mps=1.10, moving_angle_deg=135.0, moving_vegetation_amp_px=3.0, camera_jitter_sigma_px=0.0),
                dict(seq_id="syn_cal_curved_occ65_jitter", split="cal", occlusion_density=0.65, moving_speed_mps=0.75, moving_angle_deg=310.0, curved_turn_deg_per_frame=1.2, moving_vegetation_amp_px=0.0, camera_jitter_sigma_px=1.4),
                dict(seq_id="syn_cal_empty_wind_jitter", split="cal", occlusion_density=0.65, include_moving_person=False, include_stationary_person=False, moving_vegetation_amp_px=3.5, camera_jitter_sigma_px=1.4),
                dict(seq_id="syn_eval_fast_occ65", split="eval", occlusion_density=0.65, moving_speed_mps=1.35, moving_angle_deg=55.0, moving_vegetation_amp_px=0.0, camera_jitter_sigma_px=0.0),
                dict(seq_id="syn_eval_slow_occ75_wind", split="eval", occlusion_density=0.75, moving_speed_mps=0.55, moving_angle_deg=210.0, moving_vegetation_amp_px=3.0, camera_jitter_sigma_px=0.0),
                dict(seq_id="syn_eval_curved_occ70_jitter", split="eval", occlusion_density=0.70, moving_speed_mps=0.95, moving_angle_deg=155.0, curved_turn_deg_per_frame=-1.1, moving_vegetation_amp_px=1.5, camera_jitter_sigma_px=1.6),
                dict(seq_id="syn_eval_empty_wind_jitter", split="eval", occlusion_density=0.70, include_moving_person=False, include_stationary_person=False, moving_vegetation_amp_px=3.5, camera_jitter_sigma_px=1.6),
            ]
        ]

        syn_motion_rows: list[dict[str, Any]] = []
        syn_records: list[dict[str, Any]] = []
        blind_shifts_cache: dict[tuple[str, int, int], list[tuple[float, float]]] = {}
        iaos_proc_ms: dict[str, list[float]] = defaultdict(list)

        for seq in syn_suite:
            sid = seq["seq_id"]
            frames = seq["frames"]
            is_emp = (not seq["include_moving_person"]) and (not seq["include_stationary_person"])
            for t_i, fr in enumerate(frames):
                images_u8[f"syn:{sid}:raw:{t_i:02d}"] = to_uint8_display(fr)

            # Evaluate blind motion estimation accuracy at t=39 across W in {4, 8, 16, 32}
            for w_len in WINDOW_SIZES:
                win_f = frames[39 - w_len + 1 : 40]
                t_b0 = time.perf_counter()
                est = estimate_motion_blind_window(
                    win_f, fps=seq["fps"], drone_height_m=seq["drone_height_m"], fov_deg=seq["fov_deg"],
                    max_speed_mps=2.0, stabilize_camera=True,
                )
                b_ms = (time.perf_counter() - t_b0) * 1000.0
                true_dx = float(np.mean([s[0] for s in seq["oracle_shifts_xy"][39 - w_len + 2 : 40]]))
                true_dy = float(np.mean([s[1] for s in seq["oracle_shifts_xy"][39 - w_len + 2 : 40]]))
                vel_err = math.hypot(est["dx_px"] - true_dx, est["dy_px"] - true_dy)
                syn_motion_rows.append({
                    "seq_id": sid,
                    "split": seq["split"],
                    "W": w_len,
                    "is_empty": is_emp,
                    "occ_density": seq["occlusion_density"],
                    "wind_amp_px": seq["moving_vegetation_amp_px"],
                    "jitter_sigma_px": seq["camera_jitter_sigma_px"],
                    "true_dx_px": round(true_dx, 3),
                    "true_dy_px": round(true_dy, 3),
                    "est_dx_px": est["dx_px"],
                    "est_dy_px": est["dy_px"],
                    "vel_err_px_frame": round(vel_err, 3),
                    "motion_snr": est["motion_snr"],
                    "est_is_moving": est["is_moving"],
                    "est_ms": round(b_ms, 2),
                })

            # Reconstruct synthetic eval frames at SYN_EVAL_TIMESTEPS
            for t_idx in SYN_EVAL_TIMESTEPS:
                img_id = f"{sid}_t{t_idx:02d}"
                syn_records.append({
                    "img_id": img_id,
                    "seq_id": sid,
                    "split": seq["split"],
                    "t": t_idx,
                    "is_empty": is_emp,
                    "gts": seq["gt_per_frame"][t_idx],
                })
                for w_len in WINDOW_SIZES:
                    win_f = frames[t_idx - w_len + 1 : t_idx + 1]
                    # For jittered sequences, stabilize frames before oracle shift integration (camera jitter is known/stabilizable)
                    if seq["camera_jitter_sigma_px"] > 0.0:
                        win_f_stab, _ = stabilize_frames_phase_corr(win_f)
                    else:
                        win_f_stab = win_f
                    win_zero = [(0.0, 0.0)] * w_len
                    win_orac = [(0.0, 0.0)] + list(seq["oracle_shifts_xy"][t_idx - w_len + 2 : t_idx + 1])
                    win_ang = list(seq["oracle_angles_deg"][t_idx - w_len + 1 : t_idx + 1])

                    tb0 = time.perf_counter()
                    im_b = iaos_integrate_window(win_f, win_zero, radon_mode="none")
                    iaos_proc_ms[f"B_temp_avg_W{w_len}"].append((time.perf_counter() - tb0) * 1000.0)
                    images_u8[f"syn:{sid}:B_temp_avg_W{w_len}:t{t_idx:02d}"] = to_uint8_display(im_b)

                    tc0 = time.perf_counter()
                    im_c = iaos_integrate_window(win_f_stab, win_orac, radon_mode="none")
                    iaos_proc_ms[f"C_iaos_oracle_W{w_len}"].append((time.perf_counter() - tc0) * 1000.0)
                    images_u8[f"syn:{sid}:C_iaos_oracle_W{w_len}:t{t_idx:02d}"] = to_uint8_display(im_c)

                    td0 = time.perf_counter()
                    im_d = iaos_integrate_window(win_f_stab, win_orac, radon_mode="post_integral", motion_angles_deg=win_ang)
                    iaos_proc_ms[f"D_radon_oracle_W{w_len}"].append((time.perf_counter() - td0) * 1000.0)
                    images_u8[f"syn:{sid}:D_radon_oracle_W{w_len}:t{t_idx:02d}"] = to_uint8_display(im_d)

                    if w_len == 16:
                        tbl0 = time.perf_counter()
                        best_bl = estimate_motion_blind_window(
                            win_f, fps=seq["fps"], drone_height_m=seq["drone_height_m"], fov_deg=seq["fov_deg"],
                            max_speed_mps=2.0, stabilize_camera=True,
                        )
                        bl_shifts = [(0.0, 0.0)] + [(best_bl["dx_px"], best_bl["dy_px"])] * (w_len - 1)
                        bl_angs = [best_bl["angle_deg"]] * w_len
                        blind_shifts_cache[(sid, t_idx, w_len)] = bl_shifts
                        im_cb = iaos_integrate_window(win_f_stab, bl_shifts, radon_mode="none")
                        t_cb_ms = (time.perf_counter() - tbl0) * 1000.0
                        iaos_proc_ms["C_iaos_blind_W16"].append(t_cb_ms)
                        images_u8[f"syn:{sid}:C_iaos_blind_W16:t{t_idx:02d}"] = to_uint8_display(im_cb)

                        td1 = time.perf_counter()
                        im_db = iaos_integrate_window(win_f_stab, bl_shifts, radon_mode="post_integral", motion_angles_deg=bl_angs)
                        iaos_proc_ms["D_radon_blind_W16"].append(t_cb_ms + (time.perf_counter() - td1) * 1000.0)
                        images_u8[f"syn:{sid}:D_radon_blind_W16:t{t_idx:02d}"] = to_uint8_display(im_db)

        print(f"  Prepared {len(images_u8)} unique real+synthetic thermal images for cached inference.", flush=True)

        # Stage 4: Cached fixed-checkpoint inference across all 6 thermal detectors
        print("[4/5] Running/loading cached detections across all 6 fixed thermal checkpoints...", flush=True)
        preds_all, runtime_stats = run_or_load_model_caches(
            images_u8=images_u8,
            artifact_root=art,
            cache_dir=cache_dir,
            device=device,
            yolo_python=args.yolo_python,
        )

        # Evaluate synthetic SAR benchmark (cal -> eval sequence-disjoint + descriptive)
        syn_by_sid = {s["seq_id"]: s for s in syn_suite}
        cal_recs = [r for r in syn_records if r["split"] == "cal"]
        eval_recs = [r for r in syn_records if r["split"] == "eval"]

        syn_eval_rows: list[dict[str, Any]] = []
        syn_qual_bundle: dict[str, Any] = {}

        for mname, spec in MODEL_SPECS.items():
            det_ms = float(runtime_stats[mname]["ms_per_image"])
            src_thr = float(spec["source_thr"])
            conf_floor = float(spec["conf_floor"])
            rescue_thr = float(spec["rescue_thr"])
            m_preds = preds_all[mname]

            # Build prediction maps per arm over all syn_records
            arm_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
            arm_lat: dict[str, float] = {}

            # Method A: Single frame
            arm_preds["A_single"] = {r["img_id"]: m_preds[f"syn:{r['seq_id']}:raw:{r['t']:02d}"] for r in syn_records}
            arm_lat["A_single"] = det_ms

            # Methods B, C, D (image-level temporal integration & Radon)
            for arm_key in (
                [f"B_temp_avg_W{w}" for w in WINDOW_SIZES]
                + [f"C_iaos_oracle_W{w}" for w in WINDOW_SIZES]
                + [f"D_radon_oracle_W{w}" for w in WINDOW_SIZES]
                + ["C_iaos_blind_W16", "D_radon_blind_W16"]
            ):
                arm_preds[arm_key] = {r["img_id"]: m_preds[f"syn:{r['seq_id']}:{arm_key}:t{r['t']:02d}"] for r in syn_records}
                arm_lat[arm_key] = det_ms + float(np.mean(iaos_proc_ms[arm_key]))

            # Method E: MR-25-inspired temporal detection fusion (zero extra detector passes; streaming cost = det_ms + fusion_ms)
            for w_len in WINDOW_SIZES:
                for e_tag, fmode, use_blind in (
                    (f"E1_temp_strict_oracle_W{w_len}", "strict_consensus", False),
                    (f"E2_temp_rescue_oracle_W{w_len}", "consensus_rescue", False),
                    (f"E3_temp_dual_oracle_W{w_len}", "consensus_rescue_dual", False),
                ) + (((f"E4_temp_dual_blind_W{w_len}", "consensus_rescue_dual", True),) if w_len == 16 else ()):
                    pmap: dict[str, list[EvaluationPrediction]] = {}
                    tf_ms = 0.0
                    for r in syn_records:
                        sid, t_idx = r["seq_id"], r["t"]
                        seq = syn_by_sid[sid]
                        per_f = [m_preds[f"syn:{sid}:raw:{k:02d}"] for k in range(t_idx - w_len + 1, t_idx + 1)]
                        if use_blind:
                            w_shifts = blind_shifts_cache[(sid, t_idx, w_len)]
                        else:
                            w_shifts = [(0.0, 0.0)] + list(seq["oracle_shifts_xy"][t_idx - w_len + 2 : t_idx + 1])
                        tf0 = time.perf_counter()
                        fused, _ = fuse_temporal_detections(
                            per_f,
                            w_shifts,
                            image_id=r["img_id"],
                            mode=fmode,
                            conf_floor=conf_floor,
                            single_frame_rescue_conf=rescue_thr,
                        )
                        tf_ms += (time.perf_counter() - tf0) * 1000.0
                        pmap[r["img_id"]] = fused
                    arm_preds[e_tag] = pmap
                    # Report amortized streaming frame latency (1x det + fusion + optional blind est)
                    extra_bl = float(np.mean([r["est_ms"] for r in syn_motion_rows if int(r["W"]) == w_len])) if use_blind else 0.0
                    arm_lat[e_tag] = det_ms + (tf_ms / max(1, len(syn_records))) + extra_bl

            # Reference moving GT set for A_single (cal-locked on eval_recs & source-locked)
            cal_ids = [r["img_id"] for r in cal_recs]
            cal_mov_gts = [
                EvaluationGroundTruth(r["img_id"], f"{r['img_id']}_g{gi}", list(g["box"]))
                for r in cal_recs for gi, g in enumerate(r["gts"]) if g["is_moving"]
            ]
            eval_ids = [r["img_id"] for r in eval_recs]
            eval_mov_gts = [
                EvaluationGroundTruth(r["img_id"], f"{r['img_id']}_g{gi}", list(g["box"]))
                for r in eval_recs for gi, g in enumerate(r["gts"]) if g["is_moving"]
            ]

            a_cal_thr, _, _ = select_cal_threshold(cal_mov_gts, arm_preds["A_single"], cal_ids, fp_budget=0.425, iou_thr=0.25)
            ref_eval_cal_m25 = _matched_gt_ids(eval_mov_gts, arm_preds["A_single"], eval_ids, a_cal_thr, 0.25)
            ref_eval_src_m25 = _matched_gt_ids(eval_mov_gts, arm_preds["A_single"], eval_ids, src_thr, 0.25)

            for arm_key, pmap in arm_preds.items():
                # 1) Strict sequence-disjoint cal (<=0.425 FP/img) -> held-out eval
                cal_thr_425, cal_r, cal_fp = select_cal_threshold(cal_mov_gts, pmap, cal_ids, fp_budget=0.425, iou_thr=0.25)
                ev_cal = evaluate_syn_arm(
                    records=eval_recs, preds_by_id=pmap, conf_thr=cal_thr_425,
                    ref_mov_m25=ref_eval_cal_m25, latency_ms=arm_lat[arm_key],
                )
                syn_eval_rows.append({
                    "model": mname, "split": "eval_cal_locked", "budget": 0.425, "arm": arm_key,
                    "cal_R25": round(cal_r, 4), "cal_FP25": round(cal_fp, 3), **ev_cal,
                })
                # 2) Strict cal (<=0.30 FP/img) on key W=16 arms + A_single
                if arm_key in ("A_single", "B_temp_avg_W16", "C_iaos_oracle_W16", "C_iaos_blind_W16", "D_radon_oracle_W16", "E1_temp_strict_oracle_W16", "E2_temp_rescue_oracle_W16", "E3_temp_dual_oracle_W16", "E4_temp_dual_blind_W16"):
                    cal_thr_30, cr30, cf30 = select_cal_threshold(cal_mov_gts, pmap, cal_ids, fp_budget=0.30, iou_thr=0.25)
                    ev30 = evaluate_syn_arm(
                        records=eval_recs, preds_by_id=pmap, conf_thr=cal_thr_30,
                        ref_mov_m25=ref_eval_cal_m25, latency_ms=arm_lat[arm_key],
                    )
                    syn_eval_rows.append({
                        "model": mname, "split": "eval_cal_locked_030", "budget": 0.30, "arm": arm_key,
                        "cal_R25": round(cr30, 4), "cal_FP25": round(cf30, 3), **ev30,
                    })
                    # 3) Source-locked threshold (explicitly showing source-threshold shift on IAOS!)
                    ev_src = evaluate_syn_arm(
                        records=eval_recs, preds_by_id=pmap, conf_thr=src_thr,
                        ref_mov_m25=ref_eval_src_m25, latency_ms=arm_lat[arm_key],
                    )
                    syn_eval_rows.append({
                        "model": mname, "split": "eval_source_locked", "budget": -1.0, "arm": arm_key,
                        "cal_R25": None, "cal_FP25": None, **ev_src,
                    })

            # Capture qualitative synthetic showcase for dino_unet_pseudo_16c7 on syn_eval_fast_occ65 t=37
            if mname == "dino_unet_pseudo_16c7":
                q_sid, q_t = "syn_eval_fast_occ65", 37
                q_id = f"{q_sid}_t{q_t:02d}"
                q_rec = next(r for r in eval_recs if r["img_id"] == q_id)
                syn_qual_bundle = {
                    "img_single": images_u8[f"syn:{q_sid}:raw:{q_t:02d}"],
                    "img_iaos": images_u8[f"syn:{q_sid}:C_iaos_oracle_W16:t{q_t:02d}"],
                    "img_radon": images_u8[f"syn:{q_sid}:D_radon_oracle_W16:t{q_t:02d}"],
                    "gts": q_rec["gts"],
                    "det_single": [(p.box, p.confidence) for p in arm_preds["A_single"][q_id] if p.confidence >= a_cal_thr],
                    "det_iaos": [(p.box, p.confidence) for p in arm_preds["C_iaos_oracle_W16"][q_id] if p.confidence >= 0.90],
                    "det_radon": [(p.box, p.confidence) for p in arm_preds["D_radon_oracle_W16"][q_id] if p.confidence >= 0.90],
                    "det_dual": [(p.box, p.confidence) for p in arm_preds["E3_temp_dual_oracle_W16"][q_id] if p.confidence >= 0.85],
                }

        # Real IAOS unannotated qualitative / tracked-ROI diagnostics (Figure5 Linear & Nonlinear)
        real_diag_rows: list[dict[str, Any]] = []
        for sname in ("Figure5_LinearMotion", "Figure5_NonlinearMotion"):
            rm = real_eval_meta[sname]
            eval_ts = rm["eval_ts"]
            rois = rm["rois"]
            shifts = rm["shifts"]
            for mname, spec in MODEL_SPECS.items():
                src_thr = float(spec["source_thr"])
                conf_floor = float(spec["conf_floor"])
                rescue_thr = float(spec["rescue_thr"])
                m_preds = preds_all[mname]
                for arm_lbl in ("A_single", "B_temp_avg_W16", "C_iaos_roi_W16", "D_radon_roi_W16", "E_dual_W16"):
                    hits, off_alerts, roi_confs = 0, 0, []
                    for t_idx in eval_ts:
                        if arm_lbl == "A_single":
                            dets = m_preds[f"real:{sname}:raw:{t_idx:03d}"]
                        elif arm_lbl == "E_dual_W16":
                            per_f = [m_preds[f"real:{sname}:raw:{k:03d}"] for k in range(t_idx - 15, t_idx + 1)]
                            win_s = [(0.0, 0.0)] + shifts[t_idx - 14 : t_idx + 1]
                            dets, _ = fuse_temporal_detections(
                                per_f, win_s, image_id=f"{sname}_{t_idx}", mode="consensus_rescue_dual",
                                conf_floor=conf_floor, single_frame_rescue_conf=rescue_thr,
                            )
                        else:
                            dets = m_preds[f"real:{sname}:{arm_lbl}:{t_idx:03d}"]
                        kept = [p for p in dets if p.confidence >= src_thr]
                        # Check proximity to official tracked target ROI (IoU>=0.10 or center within 22 px)
                        rx1, ry1, rx2, ry2 = rois[t_idx]
                        rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
                        matched_this = False
                        for p in kept:
                            pcx, pcy = 0.5 * (p.box[0] + p.box[2]), 0.5 * (p.box[1] + p.box[3])
                            if box_iou(p.box, [rx1, ry1, rx2, ry2]) >= 0.10 or math.hypot(pcx - rcx, pcy - rcy) <= 22.0:
                                matched_this = True
                                roi_confs.append(float(p.confidence))
                            else:
                                off_alerts += 1
                        if matched_this:
                            hits += 1
                        if sname == "Figure5_LinearMotion" and mname == "dino_unet_pseudo_16c7" and t_idx == eval_ts[-1]:
                            if arm_lbl == "A_single":
                                real_vis_bundle[sname]["det_single"] = [(p.box, p.confidence) for p in kept]
                            elif arm_lbl == "C_iaos_roi_W16":
                                real_vis_bundle[sname]["det_iaos"] = [(p.box, p.confidence) for p in kept]
                            elif arm_lbl == "D_radon_roi_W16":
                                real_vis_bundle[sname]["det_radon"] = [(p.box, p.confidence) for p in kept]

                    real_diag_rows.append({
                        "sequence": sname,
                        "model": mname,
                        "arm": arm_lbl,
                        "n_eval_frames": len(eval_ts),
                        "source_thr": src_thr,
                        "roi_hit_rate": round(hits / max(1, len(eval_ts)), 4),
                        "off_roi_alerts_per_frame": round(off_alerts / max(1, len(eval_ts)), 3),
                        "mean_roi_conf": round(float(np.mean(roi_confs)), 4) if roi_confs else 0.0,
                        "annotation_note": "unannotated_tracked_roi_diagnostic_not_verified_gt_recall",
                    })

        # Stage 5: Visualizations, 57-sheet workbook, sanitized CSV/JSON exports, online W&B
        print("[5/5] Generating 8 visualizations, 57-sheet workbook, repo CSV/JSON, and online W&B logs...", flush=True)
        vis_names = generate_visualizations(
            vis_dir=vis_dir,
            real_vis_bundle=real_vis_bundle,
            real_diag_rows=real_diag_rows,
            syn_motion_rows=syn_motion_rows,
            syn_eval_rows=syn_eval_rows,
            syn_qual_bundle=syn_qual_bundle,
        )

        wb_out = args.output_dir / "LogXY_Benchmark_20261212_mr20a.xlsx"
        n_sheets = update_workbook(
            wb_in=args.workbook_in,
            wb_out=wb_out,
            syn_eval_rows=syn_eval_rows,
            real_repro_rows=real_repro_rows,
            real_diag_rows=real_diag_rows,
        )

        # Write sanitized CSV/JSON to both local output_dir and repo docs/benchmarks/
        bench_dir = args.repo_root / "docs" / "benchmarks"
        bench_dir.mkdir(parents=True, exist_ok=True)

        def _write_csv(rows_in: list[dict[str, Any]], fname: str) -> None:
            if not rows_in:
                return
            cols = list(rows_in[0].keys())
            for dest in (args.output_dir / fname, bench_dir / fname):
                with dest.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader()
                    w.writerows(rows_in)

        _write_csv(real_repro_rows, "mr20a_real_iaos_reproduction_2026-12-12.csv")
        _write_csv(real_diag_rows, "mr20a_real_iaos_roi_diagnostics_2026-12-12.csv")
        _write_csv(syn_motion_rows, "mr20a_synthetic_motion_estimation_2026-12-12.csv")
        _write_csv(syn_eval_rows, "mr20a_synthetic_sar_evaluation_2026-12-12.csv")

        aggregate = {
            "phase": "MR-20A Inverse Airborne Optical Sectioning for Moving-Person Detection",
            "date": "2026-12-12",
            "retraining_performed": False,
            "protected_test_excluded": True,
            "mr19_recheck": {
                "arxiv_id": "2606.19985",
                "title": "Vision-Reasoning-Guided Occlusion Removal from Light Fields",
                "public_code_available": False,
                "public_weights_available": False,
                "status": "CONDITIONALLY_BLOCKED_NO_PUBLIC_CODE",
                "note": "Checked arXiv:2606.19985 and JKU-ICG GitHub on 2026-12-12; Zenodo 18093179 belongs to a separate paper (How Robot Dogs See the Unseeable).",
            },
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "iaos_archive_audit": audit,
            "model_runtime_and_hashes": runtime_stats,
            "real_reproduction_rows": real_repro_rows,
            "real_roi_diagnostic_rows": real_diag_rows,
            "synthetic_motion_rows": syn_motion_rows,
            "synthetic_sar_rows": syn_eval_rows,
            "visualizations_count": len(vis_names),
            "visualizations": vis_names,
            "workbook_sheets": n_sheets,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
        }
        for dest in (args.output_dir / "aggregate.json", bench_dir / "mr20a_iaos_moving_person_2026-12-12.json"):
            dest.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

        # Online W&B aggregate-only logging + native tables/charts (zero raw media/datasets/checkpoints/predictions)
        t_syn = tracker.log_table(
            "mr20a_synthetic_sar",
            columns=list(syn_eval_rows[0].keys()),
            rows=[[r[k] for k in syn_eval_rows[0].keys()] for r in syn_eval_rows],
        )
        t_mot = tracker.log_table(
            "mr20a_synthetic_motion",
            columns=list(syn_motion_rows[0].keys()),
            rows=[[r[k] for k in syn_motion_rows[0].keys()] for r in syn_motion_rows],
        )
        t_real = tracker.log_table(
            "mr20a_real_reproduction",
            columns=list(real_repro_rows[0].keys()),
            rows=[[r[k] for k in real_repro_rows[0].keys()] for r in real_repro_rows],
        )
        t_diag = tracker.log_table(
            "mr20a_real_roi_diagnostics",
            columns=list(real_diag_rows[0].keys()),
            rows=[[r[k] for k in real_diag_rows[0].keys()] for r in real_diag_rows],
        )
        tracker.log_native_bar("mr20a_syn_mov_froc25", t_syn, label="arm", value="mov_FROC25_0425", title="MR-20A Synthetic Moving-Person FROC25 @ 0.425 FP/img")
        tracker.log_native_bar("mr20a_syn_stat_r25", t_syn, label="arm", value="stat_R25", title="MR-20A Synthetic Stationary-Person Recall@IoU25")
        tracker.log_native_bar("mr20a_syn_motion_err", t_mot, label="seq_id", value="vel_err_px_frame", title="MR-20A Blind Motion Estimation Error (px/frame)")
        tracker.log_native_bar("mr20a_real_roi_hit", t_diag, label="arm", value="roi_hit_rate", title="MR-20A Real Figure5 Tracked-ROI Hit Rate (Unannotated Diag.)")

        summary_metrics: dict[str, Any] = {
            "runtime_seconds": aggregate["runtime_seconds"],
            "real_sequences": audit["num_sequences"],
            "real_total_images": audit["total_images"],
            "unique_inferred_images": len(images_u8),
            "workbook_sheets": n_sheets,
        }
        for m in ("dino_unet_pseudo_16c7", "mr23_arm_c_pseudo", "thermal_yolo11s", "thermal_lora_full_mvr"):
            short = m.replace("dino_unet_pseudo_16c7", "dino_pseudo").replace("mr23_arm_c_pseudo", "arm_c").replace("thermal_yolo11s", "yolo").replace("thermal_lora_full_mvr", "lora")
            for a_k, lbl in [("A_single", "A"), ("B_temp_avg_W16", "B_W16"), ("C_iaos_oracle_W16", "C_orac_W16"), ("C_iaos_blind_W16", "C_blind_W16"), ("D_radon_oracle_W16", "D_orac_W16"), ("E3_temp_dual_oracle_W16", "E3_dual_W16")]:
                hit = next((r for r in syn_eval_rows if r["split"] == "eval_cal_locked" and r["model"] == m and r["arm"] == a_k), None)
                if hit:
                    summary_metrics[f"{short}/{lbl}_mov_FROC25"] = hit["mov_FROC25_0425"]
                    summary_metrics[f"{short}/{lbl}_stat_R25"] = hit["stat_R25"]
        tracker.update_summary(summary_metrics)
        print(f"[MR-20A] COMPLETE in {aggregate['runtime_seconds']:.1f}s | {n_sheets} workbook sheets | W&B: {tracker.run_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
