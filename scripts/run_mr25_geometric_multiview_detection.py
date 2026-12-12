#!/usr/bin/env python3
"""MR-25: Geometric Multi-View Person Detection and Detection-Level Fusion.

Bounded geometric multi-view pilot extending MR-08/MR-17/MR-18 on already-local
AOS TRAIN+VALID calibrated imagery (O1–O6 + empty F8/F10, 40 reference viewpoints,
192 verified reference-frame annotations; protected TEST F0–F7/F9/F11 strictly blocked).

Stages:
1. Controlled synthetic geometric validation (known 3D camera grid, targets, height
   mismatch, pose perturbations, occlusion, single-gap target, background FPs, duplicates).
2. Real AOS geometry audit + MR-18C Kurmi 3-DoF pose correction cache (anchor frozen).
3. Cached independent source-view inference across 5+1 verified fixed thermal checkpoints
   (zero retraining; shared frozen backbone pass across the 3 DinoUNet decoders).
4. Matched comparison of Methods A–G across original vs. MR-18C-corrected poses,
   corners vs. center_scale projection, view counts N in {4, 8, 16, 32}, and decoupled
   aperture radii R in {2.0, 3.5, 5.5}, plus strict scene-disjoint TRAIN7->VALID/O6 and
   6-fold LOSO calibration at <=0.425 and <=0.30 FP/image.
5. Mandatory online W&B tracking (aggregate-only), 8 programmatic visualizations,
   sanitized repo JSON/CSV exports, and 55-sheet cumulative workbook update.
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
import zipfile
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons import aos_pose_correction as apc
from forestpersons import aos_visibility as av
from forestpersons.detection import box_iou
from forestpersons.segmentation import DinoUNetInspired, load_dino_unet_inspired, mask_probabilities_to_detections
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    SAR_FP_BUDGETS,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.joint_dino_unet_fcos import DinoUNetJointFCOS
from forestpersons.mr25_multiview_fusion import (
    fuse_projected_detections,
    project_multiview_detections,
    run_synthetic_multiview_geometry_suite,
)
from forestpersons.paths import ProjectPaths
from scripts.evaluate_phase15_pop import load_model as load_mvr_model
from scripts.evaluate_phase15_pop import preprocess_thermal
from scripts.run_mr18b_aos_visibility_optimization import parse_yolo_txt_to_gts
from scripts.run_mr18c_aos_pose_correction import NON_TEST_SCENES, load_mr18b_focal_plane_params


MODEL_SPECS: dict[str, dict[str, Any]] = {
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
    "mr23_arm_c_pseudo": {
        "display": "MR-23 Arm C Pseudo",
        "kind": "mr23_arm_c",
        "rel_ckpt": "mr23_joint_dino_unet_fcos/checkpoints/arm_c_dino_unet_seg.pt",
        "sha256": None,  # verified dynamically from checkpoint payload if present
        "mask_thr": 0.70,
        "min_area": 32,
        "score_agg": "mean",
        "source_thr": 0.96,
        "conf_floor": 0.45,
        "rescue_thr": 0.985,
    },
}

BASELINE_ARMS: tuple[tuple[str, str], ...] = (
    ("A_single_ref", "R0_single_view"),
    ("B_integral_uncorr_N32", "U_glv_N32_R35_mm"),
    ("C1_integral_posecorr_N32", "P_glv_N32_R35_mm"),
    ("C2_integral_posecorr_N96", "P_glv_N96_R55_mm"),
)


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--output-dir", type=Path, default=defaults.outputs / "mr25_geometric_multiview_detection")
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--yolo-python", type=Path, default=defaults.data.parent / ".venv-yolo" / "bin" / "python")
    p.add_argument(
        "--workbook-in",
        type=Path,
        default=defaults.outputs / "mr24_historical_sar_reevaluation" / "LogXY_Benchmark_20261212_mr24.xlsx",
    )
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps", "cuda"))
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


def nested_subset_views(
    full_indices: np.ndarray,
    centers: np.ndarray,
    ref_index: int,
    target_n: int,
) -> np.ndarray:
    """Select deterministic spatially-spread subset of ``full_indices`` always retaining ``ref_index``."""

    arr = np.asarray(full_indices, dtype=np.int64)
    if len(arr) <= target_n:
        return arr
    # Deterministic evenly spaced subsample over sequence-ordered aperture indices + enforce ref_index
    pick = np.linspace(0, len(arr) - 1, target_n, dtype=int)
    chosen = arr[pick]
    if ref_index not in chosen:
        # Replace closest chosen neighbor to ref_index with ref_index
        dists = np.linalg.norm(centers[chosen, :2] - centers[ref_index, :2], axis=1)
        chosen[int(np.argmin(dists))] = int(ref_index)
    return np.sort(np.unique(chosen))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Cached Independent Inference Across All 6 Fixed Models
# ---------------------------------------------------------------------------


def _serialize_preds(preds_by_key: dict[str, list[EvaluationPrediction]]) -> dict[str, list[list[float]]]:
    return {
        k: [[float(p.box[0]), float(p.box[1]), float(p.box[2]), float(p.box[3]), float(p.confidence)] for p in v]
        for k, v in preds_by_key.items()
    }


def _deserialize_preds(raw: dict[str, list[list[float]]]) -> dict[str, list[EvaluationPrediction]]:
    return {
        k: [EvaluationPrediction(annotation_id=0, image_id=k, box=row[:4], confidence=row[4]) if False else EvaluationPrediction(k, row[:4], row[4]) for row in v]
        for k, v in raw.items()
    }


@torch.inference_mode()
def run_or_load_all_model_caches(
    *,
    frame_uint8: dict[str, np.ndarray],
    baseline_uint8: dict[str, np.ndarray],
    outputs_root: Path,
    cache_dir: Path,
    device: torch.device,
    yolo_python: Path,
) -> tuple[dict[str, dict[str, list[EvaluationPrediction]]], dict[str, dict[str, list[EvaluationPrediction]]], dict[str, Any]]:
    """Run independent inference once per unique source frame + MR-18C baseline image and cache to disk."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    all_keys_src = sorted(frame_uint8.keys())
    all_keys_base = sorted(baseline_uint8.keys())
    src_preds_all: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    base_preds_all: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    runtime_stats: dict[str, Any] = {}

    # 1. Verify checkpoint SHA-256s up front
    verified_ckpts: dict[str, Path] = {}
    for mname, spec in MODEL_SPECS.items():
        cpath = outputs_root / spec["rel_ckpt"]
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing verified checkpoint for {mname}: {cpath}")
        actual_sha = sha256_file(cpath)
        if spec["sha256"] is not None and actual_sha.lower() != spec["sha256"].lower():
            raise ValueError(f"SHA-256 mismatch for {mname}: expected {spec['sha256']}, got {actual_sha}")
        verified_ckpts[mname] = cpath
        runtime_stats[mname] = {"checkpoint_sha256": actual_sha}

    # Combine unique source frames + baseline images into one unified key namespace for inference
    combined_u8: dict[str, np.ndarray] = {}
    for k in all_keys_src:
        combined_u8[f"src::{k}"] = frame_uint8[k]
    for k in all_keys_base:
        combined_u8[f"base::{k}"] = baseline_uint8[k]
    comb_keys = sorted(combined_u8.keys())

    def _split_and_store(mname: str, comb_preds: dict[str, list[EvaluationPrediction]], rt: dict[str, Any]) -> None:
        sp = {k: comb_preds[f"src::{k}"] for k in all_keys_src}
        bp = {k: comb_preds[f"base::{k}"] for k in all_keys_base}
        src_preds_all[mname] = sp
        base_preds_all[mname] = bp
        runtime_stats[mname].update(rt)
        (cache_dir / f"{mname}.json").write_text(
            json.dumps({"runtime": rt, "src": _serialize_preds(sp), "base": _serialize_preds(bp)}),
            encoding="utf-8",
        )

    def _try_load(mname: str) -> bool:
        cp = cache_dir / f"{mname}.json"
        if not cp.is_file():
            return False
        payload = json.loads(cp.read_text(encoding="utf-8"))
        if set(payload.get("src", {}).keys()) == set(all_keys_src) and set(payload.get("base", {}).keys()) == set(all_keys_base):
            src_preds_all[mname] = _deserialize_preds(payload["src"])
            base_preds_all[mname] = _deserialize_preds(payload["base"])
            runtime_stats[mname].update(payload["runtime"])
            print(f"  [cache hit] {mname}: {len(all_keys_src)} src + {len(all_keys_base)} base frames", flush=True)
            return True
        return False

    # 2. Group A: All 3 DinoUNet models sharing ONE frozen DINOv3 ViT-S/16 pass at 256x320!
    dino_models = ["dino_unet_pseudo_16c7", "dino_unet_box_16c7", "mr23_arm_c_pseudo"]
    missing_dino = [m for m in dino_models if not _try_load(m)]
    if missing_dino:
        print(f"  [infer] Running shared-backbone 256x320 DinoUNet decoders for {missing_dino} on {len(comb_keys)} images...", flush=True)
        base_model = load_dino_unet_inspired(local_files_only=True).to(device).eval()
        # Instantiate trainable heads/decoders
        decoders: dict[str, Any] = {}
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
                # MR-23 Arm C checkpoint (DinoUNetJointFCOS with enable_fcos_head=False, enable_seg_head=True)
                mod = DinoUNetJointFCOS(None, enable_fcos_head=False, enable_seg_head=True)
                mod.load_state_dict(payload["trainable_state"], strict=True)
                mod.to(device).eval()
                decoders[m] = ("mr23_arm_c", mod)

        out_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {m: {} for m in missing_dino}
        t_bb = 0.0
        t_dec = {m: 0.0 for m in missing_dino}
        peak = 0
        bs = 8
        for i0 in range(0, len(comb_keys), bs):
            bkeys = comb_keys[i0 : i0 + bs]
            batch_np = []
            for k in bkeys:
                im = Image.fromarray(combined_u8[k], mode="L").resize((320, 256), Image.Resampling.BILINEAR)
                g = np.asarray(im, dtype=np.float32) / 255.0
                batch_np.append(np.stack([g, g, g], axis=0))
            x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device=device, dtype=torch.float32)

            tb0 = time.perf_counter()
            x_norm = (x - base_model.image_mean) / base_model.image_std
            outputs = base_model.backbone(pixel_values=x_norm, output_hidden_states=True, return_dict=True)
            h_grid, w_grid = 256 // 16, 320 // 16
            n_patch = h_grid * w_grid
            grids = []
            for layer_idx in (3, 6, 9, 12):
                tokens = outputs.hidden_states[layer_idx][:, -n_patch:, :]
                grids.append(tokens.transpose(1, 2).reshape(len(bkeys), base_model.hidden_size, h_grid, w_grid).contiguous().float())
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
                        source_size=(512, 512),
                        mask_threshold=float(spec["mask_thr"]),
                        minimum_area=int(spec["min_area"]),
                        score_aggregation=str(spec["score_agg"]),
                    )
                    out_preds[m][k] = [EvaluationPrediction(k, list(d["box"]), float(d["confidence"])) for d in dets]
                t_dec[m] += time.perf_counter() - td0

        n_tot = max(len(comb_keys), 1)
        for m in missing_dino:
            # Measure realistic standalone per-image cost (backbone + decoder + postproc)
            ms_img = ((t_bb + t_dec[m]) / n_tot) * 1000.0
            _split_and_store(
                m,
                out_preds[m],
                {
                    "num_images": n_tot,
                    "ms_per_image": round(ms_img, 3),
                    "peak_device_mib": round(peak / (1024.0 * 1024.0), 1),
                    "rss_mib": round(rss_mib(), 1),
                },
            )
            print(f"    done {m}: {ms_img:.2f} ms/img (batched shared-backbone)", flush=True)
        del base_model, decoders
        if device.type == "mps":
            torch.mps.empty_cache()

    # 3. Group B: Thermal YOLO11s in isolated .venv-yolo
    if not _try_load("thermal_yolo11s"):
        print(f"  [infer] Running Thermal YOLO11s via isolated .venv-yolo on {len(comb_keys)} images...", flush=True)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            manifest = []
            for idx, k in enumerate(comb_keys):
                p_png = tdp / f"{idx:05d}.png"
                Image.fromarray(combined_u8[k], mode="L").save(p_png)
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
        boxes = res.boxes
        preds[r["key"]] = [
            [float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])]
            for x in boxes.data.cpu().tolist() if int(x[5]) == 0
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
            comb_preds = _deserialize_preds(pl["predictions"])
            _split_and_store("thermal_yolo11s", comb_preds, pl["runtime"])
            print(f"    done thermal_yolo11s: {pl['runtime']['ms_per_image']:.2f} ms/img", flush=True)

    # 4. Group C: Frozen Full-MVR & LoRA Full-MVR (exact load_mvr_model preprocessing)
    for mname in ("thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
        if _try_load(mname):
            continue
        print(f"  [infer] Running {mname} on {len(comb_keys)} images...", flush=True)
        _, infer = load_mvr_model(verified_ckpts[mname], device)
        comb_preds: dict[str, list[EvaluationPrediction]] = {}
        peak = 0
        t0 = time.perf_counter()
        for idx, k in enumerate(comb_keys, start=1):
            im = Image.fromarray(combined_u8[k], mode="L")
            decoded = infer(preprocess_thermal(im))
            comb_preds[k] = [EvaluationPrediction(k, list(d["box"]), float(d["confidence"])) for d in decoded]
            if device.type == "mps" and idx % 200 == 0:
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
                print(f"    {mname}: {idx}/{len(comb_keys)} ({(time.perf_counter()-t0):.1f}s)", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
            peak = max(peak, int(torch.mps.driver_allocated_memory()))
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
        elapsed = time.perf_counter() - t0
        rt = {
            "num_images": len(comb_keys),
            "ms_per_image": round((elapsed / max(1, len(comb_keys))) * 1000.0, 3),
            "peak_device_mib": round(peak / (1024.0 * 1024.0), 1),
            "rss_mib": round(rss_mib(), 1),
        }
        _split_and_store(mname, comb_preds, rt)
        print(f"    done {mname}: {rt['ms_per_image']:.2f} ms/img ({elapsed:.1f}s total)", flush=True)

    return src_preds_all, base_preds_all, runtime_stats


# ---------------------------------------------------------------------------
# Evaluation, Calibration (TRAIN7->O6 & 6-Fold LOSO), Visualizations & Workbook
# ---------------------------------------------------------------------------


def _matched_gt_set(
    gts: list[EvaluationGroundTruth],
    preds: list[EvaluationPrediction],
    vp_ids: list[str],
    thr: float,
    iou_thr: float,
) -> set[tuple[str, str]]:
    from forestpersons.evaluation import _match_predictions_at_iou
    gt_by = defaultdict(list)
    pr_by = defaultdict(list)
    for g in gts:
        gt_by[g.image_id].append(g)
    for p in preds:
        if p.confidence >= thr:
            pr_by[p.image_id].append(p)
    matched: set[tuple[str, str]] = set()
    for vid in vp_ids:
        ig = gt_by.get(vid, [])
        ip = sorted(pr_by.get(vid, []), key=lambda x: x.confidence, reverse=True)[:100]
        for _, mgt, _ in _match_predictions_at_iou(ig, ip, iou_thr):
            if mgt is not None:
                matched.add((vid, str(mgt.annotation_id)))
    return matched


def evaluate_prediction_set(
    *,
    vp_list: list[dict[str, Any]],
    preds_by_vp: dict[str, list[EvaluationPrediction]],
    conf_thr: float,
    ref_matched25: set[tuple[str, int]],
    ref_matched50: set[tuple[str, int]],
    latency_ms_vp: float,
) -> dict[str, Any]:
    vp_ids = [v["vp_id"] for v in vp_list]
    all_gt = [g for v in vp_list for g in v["gts"]]
    all_preds = [
        EvaluationPrediction(vid, list(p.box), float(p.confidence))
        for vid in vp_ids
        for p in preds_by_vp.get(vid, [])
    ]
    sar = evaluate_sar_detection_suite(all_gt, all_preds, vp_ids, confidence_threshold=conf_thr, fp_budgets=SAR_FP_BUDGETS)
    op25 = sar["operating_by_iou"]["iou25"]
    op50 = sar["operating_by_iou"]["iou50"]
    op75 = sar["operating_by_iou"]["iou75"]
    f25 = sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    f50 = sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]

    # Empty-scene FP/img on F8 & F10
    empty_ids = [v["vp_id"] for v in vp_list if v["is_empty"]]
    empty_fp = sum(1 for vid in empty_ids for p in preds_by_vp.get(vid, []) if p.confidence >= conf_thr) / max(len(empty_ids), 1)

    m25 = _matched_gt_set(all_gt, all_preds, vp_ids, conf_thr, 0.25)
    m50 = _matched_gt_set(all_gt, all_preds, vp_ids, conf_thr, 0.50)
    rec25 = len(m25 - ref_matched25)
    lost25 = len(ref_matched25 - m25)
    rec50 = len(m50 - ref_matched50)
    lost50 = len(ref_matched50 - m50)
    net25 = rec25 - lost25
    ms_per_net_rec25 = round(latency_ms_vp * len(vp_ids) / net25, 1) if net25 > 0 else None

    return {
        "conf_thr": round(float(conf_thr), 4),
        "latency_ms_vp": round(float(latency_ms_vp), 2),
        "AP": round(sar["coco_standard"]["AP"], 4),
        "AP25": round(sar["ap_by_iou"]["AP25"], 4),
        "AP50": round(sar["ap_by_iou"]["AP50"], 4),
        "AP75": round(sar["ap_by_iou"]["AP75"], 4),
        "R25": round(op25["recall"], 4),
        "P25": round(op25["precision"], 4),
        "F1_25": round(op25["f1"], 4),
        "FP25_img": round(op25["fp_per_image"], 4),
        "R50": round(op50["recall"], 4),
        "P50": round(op50["precision"], 4),
        "F1_50": round(op50["f1"], 4),
        "FP50_img": round(op50["fp_per_image"], 4),
        "R75": round(op75["recall"], 4),
        "FROC25_015": round(f25["0.15"], 4),
        "FROC25_025": round(f25["0.25"], 4),
        "FROC25_030": round(f25["0.3"], 4),
        "FROC25_035": round(f25["0.35"], 4),
        "FROC25_0425": round(f25["0.425"], 4),
        "FROC50_030": round(f50["0.3"], 4),
        "FROC50_0425": round(f50["0.425"], 4),
        "ctr_err25_px": round(op25["center_error_px_median"], 2) if not math.isnan(op25["center_error_px_median"]) else None,
        "area_ratio25": round(op25["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op25["pred_to_gt_area_ratio_median"]) else None,
        "empty_FP_img": round(float(empty_fp), 4),
        "tp_rec25": int(rec25),
        "tp_lost25": int(lost25),
        "net_rec25": int(net25),
        "tp_rec50": int(rec50),
        "tp_lost50": int(lost50),
        "ms_per_net_rec25": ms_per_net_rec25,
    }


def select_best_arm_and_thr_on_cal(
    cal_vps: list[dict[str, Any]],
    candidate_preds: dict[str, dict[str, list[EvaluationPrediction]]],
    fp_budget: float = 0.425,
    iou_thr: float = 0.25,
) -> tuple[str, float, float, float]:
    """Strictly calibration-only selection of (arm_id, threshold) maximizing Recall@iou_thr with FP<=budget.

    Uses a single exact descending-confidence greedy one-to-one matching pass per
    calibration image (identical to ``evaluate_froc_at_iou`` / ``evaluate_custom_metrics``),
    evaluating every unique confidence cutoff atomically.
    """

    from forestpersons.evaluation import _match_predictions_at_iou

    cal_ids = [v["vp_id"] for v in cal_vps]
    gt_by_id = {v["vp_id"]: v["gts"] for v in cal_vps}
    total_gt = sum(len(v["gts"]) for v in cal_vps)
    n_imgs = max(len(cal_ids), 1)
    best = ("", 1.0, -1.0, 999.0)
    if total_gt == 0:
        return best

    for arm_id, pmap in candidate_preds.items():
        scored: list[tuple[float, int, int]] = []
        for vid in cal_ids:
            img_gt = gt_by_id.get(vid, [])
            img_preds = sorted(pmap.get(vid, []), key=lambda p: p.confidence, reverse=True)[:100]
            for pred, mgt, _ in _match_predictions_at_iou(img_gt, img_preds, iou_thr):
                is_tp = 1 if mgt is not None else 0
                scored.append((float(pred.confidence), is_tp, 1 - is_tp))
        scored.sort(key=lambda x: x[0], reverse=True)
        # Always consider threshold > max_score (0 TP, 0 FP) as fallback
        if 0.0 <= fp_budget + 1e-12:
            if 0.0 > best[2] + 1e-12 or (abs(0.0 - best[2]) <= 1e-12 and 0.0 < best[3]):
                best = (arm_id, 1.0, 0.0, 0.0)
        tp_cum = 0
        fp_cum = 0
        i = 0
        n_s = len(scored)
        while i < n_s:
            conf = scored[i][0]
            while i < n_s and scored[i][0] == conf:
                tp_cum += scored[i][1]
                fp_cum += scored[i][2]
                i += 1
            fp_img = fp_cum / float(n_imgs)
            rec = tp_cum / float(total_gt)
            if fp_img <= fp_budget + 1e-12:
                if rec > best[2] + 1e-12 or (abs(rec - best[2]) <= 1e-12 and fp_img < best[3]):
                    best = (arm_id, float(conf), float(rec), float(fp_img))
            else:
                # fp_img is monotonically non-decreasing as threshold drops
                break
    return best


def generate_visualizations(
    vis_dir: Path,
    syn_agg: list[dict[str, Any]],
    syn_proj: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    qual_data: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. Synthetic geometric validation & single-gap ablation
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    regimes = ["accurate_h0", "accurate_h15_height_mismatch", "trans_err_025m", "rot_err_12deg", "combined_err_heavy_occ70"]
    rlbls = ["Acc\nh=0m", "Height\nh=1.5m", "Trans\n0.25m", "Rot\n1.2°", "Comb+\nOcc70%"]
    rx = np.arange(len(regimes))
    for idx, (pm, col) in enumerate([("corners", "#1f77b4"), ("center_scale", "#2ca02c")]):
        vals = [float(np.mean([r["mean_proj_err_px"] for r in syn_proj if r["regime"] == rg and r["proj_mode"] == pm])) for rg in regimes]
        axes[0].bar(rx + (idx - 0.5) * 0.36, vals, 0.36, label=pm, color=col, alpha=0.9)
    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(rlbls, fontsize=8.5)
    axes[0].set_ylabel("Mean Projection Error (px)")
    axes[0].set_title("Synthetic Projection Error: Corners vs. Center+Scale", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    methods_syn = ["A_single_ref", "D_proj_nms", "E_proj_wbf", "F_consensus_strict", "F_consensus_rescue", "G_vis_geom_fusion"]
    mlbls = ["A:Ref", "D:NMS", "E:WBF", "F:Strict", "F:Rescue", "G:VisGeom"]
    mx = np.arange(len(methods_syn))
    r25_s = [float(np.mean([r["R25"] for r in syn_agg if r["method"] == m])) for m in methods_syn]
    sg_s = [float(np.mean([r["single_gap_survival_rate"] for r in syn_agg if r["method"] == m])) for m in methods_syn]
    axes[1].bar(mx - 0.18, r25_s, 0.35, label="Mean R25 (all regimes)", color="#1f77b4")
    axes[1].bar(mx + 0.18, sg_s, 0.35, label="Single-Gap Target Survival", color="#ff7f0e")
    axes[1].set_xticks(mx)
    axes[1].set_xticklabels(mlbls, fontsize=8.5)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("Rate")
    axes[1].set_title("Synthetic Recall & Single-View Occluded Target Survival", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    fig.suptitle("MR-25: Controlled Synthetic Multi-View Geometry & Consensus Validation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "01_synthetic_geometry_and_single_gap_ablation.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # Helper to look up real rows
    rmap = {(r["model"], r["arm_id"]): r for r in overall_rows}
    models_order = list(MODEL_SPECS.keys())
    short_m = [MODEL_SPECS[m]["display"] for m in models_order]

    # 2. Methods A..G SAR Comparison (FROC25@0.425 and AP25) across all 6 detectors
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    comp_arms = [
        ("A_single_ref", "A: Single Ref", "#7f7f7f"),
        ("B_integral_uncorr_N32", "B: Int Uncorr N32", "#1f77b4"),
        ("C1_integral_posecorr_N32", "C1: Int PoseCorr N32", "#17becf"),
        ("D_proj_nms_N16_R35_orig_ctr", "D: Proj NMS N16", "#ff7f0e"),
        ("E_proj_wbf_N16_R35_orig_ctr", "E: Proj WBF N16", "#9467bd"),
        ("F_cons_rescue_N16_R35_orig_ctr", "F: Consensus+Rescue N16", "#2ca02c"),
        ("G_vis_geom_N16_R35_orig_ctr", "G: Vis+Geom N16", "#d62728"),
    ]
    x = np.arange(len(models_order))
    w = 0.115
    for ax, metric, title in [
        (axes[0], "FROC25_0425", "Matched-FP FROC@IoU25 (0.425 FP/img)"),
        (axes[1], "AP25", "Ranked AP25 (separate from COCO AP)"),
    ]:
        for idx, (aid, lbl, col) in enumerate(comp_arms):
            vals = [rmap[(m, aid)][metric] for m in models_order]
            ax.bar(x + (idx - 3.0) * w, vals, w, label=lbl, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(short_m, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("MR-25: Methods A–G Across 6 Fixed Thermal Detectors (40 AOS TRAIN+VALID Viewpoints)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "02_methods_A_to_G_sar_comparison.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 3. Recall (FROC25@0.425) vs View Count N={1,4,8,16,32} and Aperture Radius R={2.0,3.5,5.5}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    ns = [1, 4, 8, 16, 32]
    colors_m = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for m, col in zip(models_order, colors_m):
        ys_n = [rmap[(m, "A_single_ref")]["FROC25_0425"]] + [
            rmap[(m, f"G_vis_geom_N{n}_R35_orig_ctr")]["FROC25_0425"] for n in (4, 8, 16, 32)
        ]
        axes[0].plot(ns, ys_n, "-o", color=col, linewidth=2.0, label=MODEL_SPECS[m]["display"])
    axes[0].set_xlabel("Number of Views N (R = 3.5, Method G Vis+Geom)")
    axes[0].set_ylabel("FROC@IoU25 at 0.425 FP/img")
    axes[0].set_title("SAR Recall vs. View Count N", fontsize=10, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)

    rs = [2.0, 3.5, 5.5]
    rtags = ["R20", "R35", "R55"]
    for m, col in zip(models_order, colors_m):
        ys_r = [rmap[(m, f"G_vis_geom_N16_{rt}_orig_ctr")]["FROC25_0425"] for rt in rtags]
        axes[1].plot(rs, ys_r, "-s", color=col, linewidth=2.0, label=MODEL_SPECS[m]["display"])
    axes[1].set_xlabel("Aperture Radius R (Fixed N = 16, Method G Vis+Geom)")
    axes[1].set_ylabel("FROC@IoU25 at 0.425 FP/img")
    axes[1].set_title("Decoupled Aperture Radius Sensitivity (Fixed N = 16)", fontsize=10, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.5)
    fig.suptitle("MR-25: View-Count Scaling & Aperture Radius Decoupling", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "03_recall_and_fp_vs_view_count_N.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 4. FROC25 & FROC50 curves for top detectors (DinoUNet Pseudo 16C.7 + LoRA MVR)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    fb = [0.15, 0.25, 0.30, 0.35, 0.425]
    for ax, m in [(axes[0], "dino_unet_pseudo_16c7"), (axes[1], "thermal_lora_full_mvr")]:
        for aid, lbl, col, ls in [
            ("A_single_ref", "A: Single Ref", "#7f7f7f", "-"),
            ("C2_integral_posecorr_N96", "C2: Int PoseCorr N96", "#17becf", "-"),
            ("E_proj_wbf_N16_R35_orig_ctr", "E: Proj WBF N16", "#9467bd", "--"),
            ("F_cons_rescue_N16_R35_orig_ctr", "F: Consensus+Rescue N16", "#2ca02c", "-."),
            ("G_vis_geom_N16_R35_orig_ctr", "G: Vis+Geom N16", "#d62728", "-"),
        ]:
            r = rmap[(m, aid)]
            y25 = [r["FROC25_015"], r["FROC25_025"], r["FROC25_030"], r["FROC25_035"], r["FROC25_0425"]]
            ax.plot(fb, y25, ls, marker="o", color=col, linewidth=2.0, label=lbl)
        ax.set_xlabel("FP / Image Budget")
        ax.set_ylabel("FROC@IoU25 Recall")
        ax.set_title(f"{MODEL_SPECS[m]['display']} — FROC@IoU25", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-25: FROC@IoU25 Curves — Single vs. Integral vs. Geometric Detection Fusion", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "04_froc25_and_froc50_curves.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 5. Pose Correction & Projection Mode (corners vs center_scale) Ablation
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    d_pose = [
        (rmap[(m, "G_vis_geom_N16_R35_pose_ctr")]["AP25"] - rmap[(m, "G_vis_geom_N16_R35_orig_ctr")]["AP25"]) * 100.0
        for m in models_order
    ]
    d_froc = [
        (rmap[(m, "G_vis_geom_N16_R35_pose_ctr")]["FROC25_0425"] - rmap[(m, "G_vis_geom_N16_R35_orig_ctr")]["FROC25_0425"]) * 100.0
        for m in models_order
    ]
    axes[0].bar(x - 0.18, d_pose, 0.35, label="ΔAP25 (pp)", color="#1f77b4")
    axes[0].bar(x + 0.18, d_froc, 0.35, label="ΔFROC25@0.425 (pp)", color="#2ca02c")
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_m, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Pose-Corrected − Original (pp)")
    axes[0].set_title("Effect of MR-18C Pose Correction on Method G (N=16)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    d_proj_ap = [
        (rmap[(m, "G_vis_geom_N16_R35_orig_ctr")]["AP25"] - rmap[(m, "G_vis_geom_N16_R35_orig_cor")]["AP25"]) * 100.0
        for m in models_order
    ]
    d_proj_ap50 = [
        (rmap[(m, "G_vis_geom_N16_R35_orig_ctr")]["AP50"] - rmap[(m, "G_vis_geom_N16_R35_orig_cor")]["AP50"]) * 100.0
        for m in models_order
    ]
    axes[1].bar(x - 0.18, d_proj_ap, 0.35, label="ΔAP25 (pp)", color="#ff7f0e")
    axes[1].bar(x + 0.18, d_proj_ap50, 0.35, label="ΔAP50 (pp)", color="#9467bd")
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_m, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Center+Scale − Corners (pp)")
    axes[1].set_title("Box Projection Mode: Center+Scale vs. 4-Corners (N=16)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    fig.suptitle("MR-25: Pose Correction & Box-Projection Mode Ablations", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "05_pose_correction_and_box_proj_ablation.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 6. Performance vs Total Multi-View Inference Cost (log ms/viewpoint)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for m, col in zip(models_order, colors_m):
        pts_arm = ["A_single_ref", "C1_integral_posecorr_N32", "G_vis_geom_N4_R35_orig_ctr", "G_vis_geom_N8_R35_orig_ctr", "G_vis_geom_N16_R35_orig_ctr", "G_vis_geom_N32_R35_orig_ctr"]
        xs_ms = [max(rmap[(m, a)]["latency_ms_vp"], 1.0) for a in pts_arm]
        ys_r = [rmap[(m, a)]["FROC25_0425"] for a in pts_arm]
        ax.scatter(xs_ms, ys_r, color=col, s=75, alpha=0.88, label=MODEL_SPECS[m]["display"])
        ax.plot(xs_ms[2:], ys_r[2:], "--", color=col, alpha=0.65)
        ax.annotate(f"{MODEL_SPECS[m]['display']}\nN=1", (xs_ms[0], ys_r[0]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Total Compute Cost per Viewpoint (ms, log scale)")
    ax.set_ylabel("FROC@IoU25 at 0.425 FP/img")
    ax.set_title("MR-25: SAR Detection Performance vs. Multi-View Computational Cost", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = vis_dir / "06_performance_vs_inference_cost.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    # 7. Qualitative multi-view projection & fusion panel on a real TRAIN+VALID positive viewpoint
    if qual_data.get("pos_example"):
        ex = qual_data["pos_example"]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
        # Panel 1: Source view 0 (reference) + GT + single-view detections
        axes[0].imshow(ex["ref_img"], cmap="inferno")
        for g in ex["gts"]:
            axes[0].add_patch(patches.Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1], lw=1.8, ec="lime", fc="none"))
        for b, sc in ex["ref_dets"]:
            axes[0].add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], lw=1.4, ec="cyan", ls="--", fc="none"))
        axes[0].set_title(f"Ref View ({ex['vp_id']})\nGreen=GT, Cyan=Single", fontsize=8.5)
        # Panel 2: Neighbor source view + its independent detections
        axes[1].imshow(ex["nbr_img"], cmap="inferno")
        for b, sc in ex["nbr_dets"]:
            axes[1].add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], lw=1.4, ec="yellow", fc="none"))
        axes[1].set_title(f"Neighbor View (b={ex['nbr_baseline']:.1f})\nYellow=Independent Dets", fontsize=8.5)
        # Panel 3: All N=16 projected detections onto reference frame
        axes[2].imshow(ex["ref_img"], cmap="inferno")
        for g in ex["gts"]:
            axes[2].add_patch(patches.Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1], lw=1.8, ec="lime", fc="none"))
        for b in ex["proj_boxes"]:
            axes[2].add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], lw=0.7, ec="orange", alpha=0.55, fc="none"))
        axes[2].set_title(f"Projected N=16 Boxes ({len(ex['proj_boxes'])})\nOrange=Reprojected", fontsize=8.5)
        # Panel 4: Fused Method G detections vs GT
        axes[3].imshow(ex["ref_img"], cmap="inferno")
        for g in ex["gts"]:
            axes[3].add_patch(patches.Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1], lw=1.8, ec="lime", fc="none"))
        for b, sc in ex["fused_dets"]:
            axes[3].add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], lw=1.8, ec="white", fc="none"))
            axes[3].text(b[0], max(8, b[1]-3), f"{sc:.2f}", color="white", fontsize=7, fontweight="bold")
        axes[3].set_title("Method G Fused Output\nWhite=Fused, Green=GT", fontsize=8.5)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"MR-25 Qualitative Geometric Multi-View Pipeline ({ex['model']})", fontsize=11, fontweight="bold")
        fig.tight_layout()
        p = vis_dir / "07_qualitative_multiview_projection_and_fusion.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        created.append(p.name)

    # 8. Empty-scene FP suppression (F8/F10) & failure case analysis
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    efp_arms = [
        ("A_single_ref", "A: Single", "#7f7f7f"),
        ("D_proj_nms_N16_R35_orig_ctr", "D: Proj NMS", "#ff7f0e"),
        ("F_cons_strict_N16_R35_orig_ctr", "F: Strict Cons", "#1f77b4"),
        ("F_cons_rescue_N16_R35_orig_ctr", "F: Rescue Cons", "#2ca02c"),
        ("G_vis_geom_N16_R35_orig_ctr", "G: Vis+Geom", "#d62728"),
    ]
    w5 = 0.16
    for idx, (aid, lbl, col) in enumerate(efp_arms):
        vals = [rmap[(m, aid)]["empty_FP_img"] for m in models_order]
        axes[0].bar(x + (idx - 2.0) * w5, vals, w5, label=lbl, color=col, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_m, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Empty-Scene FP / Image (F8 + F10)")
    axes[0].set_title("Background FP Suppression on Empty Forest Flights (F8/F10)", fontsize=9.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5)

    # Right panel: Empty-scene visual example or recovered vs lost TPs at IoU25
    rec_v = [rmap[(m, "G_vis_geom_N16_R35_orig_ctr")]["tp_rec25"] for m in models_order]
    lost_v = [-rmap[(m, "G_vis_geom_N16_R35_orig_ctr")]["tp_lost25"] for m in models_order]
    axes[1].bar(x - 0.18, rec_v, 0.35, label="Recovered TPs vs Single Ref (+)", color="#2ca02c")
    axes[1].bar(x + 0.18, lost_v, 0.35, label="Lost TPs vs Single Ref (−)", color="#d62728")
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_m, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Reference-Frame TP Count Change (IoU25)")
    axes[1].set_title("Recovered vs. Lost Reference-Frame TPs (Method G N=16 vs A)", fontsize=9.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("MR-25: Empty-Scene False Positive Suppression & TP Recovery/Loss Audit", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = vis_dir / "08_qualitative_failure_cases_and_empty_fp.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    created.append(p.name)

    return created


def update_workbook(
    wb_in: Path,
    wb_out: Path,
    overall_rows: list[dict[str, Any]],
    loso_rows: list[dict[str, Any]],
    syn_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(wb_in)
    hfill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hfont = Font(bold=True, color="FFFFFF")

    if "MR25 Methods_N_R_SAR" in wb.sheetnames:
        del wb["MR25 Methods_N_R_SAR"]
    ws1 = wb.create_sheet(title="MR25 Methods_N_R_SAR")
    if overall_rows:
        cols = list(overall_rows[0].keys())
        ws1.append(cols)
        for c in ws1[1]:
            c.fill = hfill
            c.font = hfont
        for r in overall_rows:
            ws1.append([r.get(k) for k in cols])

    if "MR25 LOSO_Syn_Cost" in wb.sheetnames:
        del wb["MR25 LOSO_Syn_Cost"]
    ws2 = wb.create_sheet(title="MR25 LOSO_Syn_Cost")
    if loso_rows:
        lcols = list(loso_rows[0].keys())
        ws2.append(lcols)
        for c in ws2[1]:
            c.fill = hfill
            c.font = hfont
        for r in loso_rows:
            ws2.append([r.get(k) for k in lcols])
    ws2.append([])
    if syn_rows:
        sr = ws2.max_row + 1
        scols = list(syn_rows[0].keys())
        ws2.append(scols)
        for c in ws2[sr]:
            c.fill = hfill
            c.font = hfont
        for r in syn_rows:
            ws2.append([r.get(k) for k in scols])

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
        raise RuntimeError("MR-25 requires mandatory online W&B tracking (--wandb-mode online).")

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output_dir / "visualizations"
    cache_dir = args.output_dir / "pred_cache"
    pose_cache_path = args.output_dir / "mr18c_pose_corrections_N32_R35.json"

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="mr25_geometric_multiview_detection",
            group="mr25_geometric_multiview_detection",
            phase="mr25",
            tags=("mr25", "multiview", "geometric-fusion", "aos", "sar", "iou25"),
        ),
        config={
            "phase": "MR-25",
            "device": str(device),
            "protected_test_excluded": True,
            "models": list(MODEL_SPECS.keys()),
            "view_counts": [4, 8, 16, 32],
            "aperture_radii": [2.0, 3.5, 5.5],
        },
        job_type="evaluation",
    )

    try:
        # 1. Controlled synthetic geometric validation
        print("[1/5] Running controlled synthetic multi-view geometry validation...", flush=True)
        syn_agg, syn_diag = run_synthetic_multiview_geometry_suite(seeds=(20261212, 20261213, 20261214))

        # 2. Load real TRAIN+VALID AOS geometry, 40 reference viewpoints, & MR-18C pose corrections
        print("[2/5] Loading 40 calibrated TRAIN+VALID AOS viewpoints & geometry...", flush=True)
        raw_root = data_root / "aos" / "raw_lowres" / "RAW_lowresRGB"
        yolo_zip = data_root / "aos" / "downloads" / "YOLO.zip"
        mr18b_csv = out_root / "mr18b_aos_visibility_optimization" / "real_optimization_per_viewpoint.csv"
        mr18c_recon_root = out_root / "mr18c_aos_pose_correction" / "reconstructed_images"
        vp_focal = load_mr18b_focal_plane_params(mr18b_csv)
        K = av.flir_rectified_intrinsics()

        pose_cache: dict[str, Any] = json.loads(pose_cache_path.read_text()) if pose_cache_path.is_file() else {}
        vp_list: list[dict[str, Any]] = []
        frame_uint8: dict[str, np.ndarray] = {}
        baseline_uint8: dict[str, np.ndarray] = {}
        scene_extrinsics: dict[str, np.ndarray] = {}

        with zipfile.ZipFile(yolo_zip) as zf:
            znames = set(zf.namelist())
            for split, scene, is_empty in NON_TEST_SCENES:
                av.assert_non_test_scene(split, scene)
                sc_raw = raw_root / scene
                poses_data = json.loads((sc_raw / "poses" / "thermal_poses.json").read_text(encoding="utf-8"))["images"]
                imgs_list, Ms_list, stems = [], [], []
                for it in poses_data:
                    fn = it["imagefile"]
                    p_img = sc_raw / "thermal_rect_meanAdj" / fn
                    if not p_img.is_file():
                        continue
                    imgs_list.append(np.asarray(Image.open(p_img), dtype=np.float32))
                    Ms_list.append(np.asarray(it["M3x4"], dtype=np.float64))
                    stems.append(Path(fn).stem)
                raw_stack = np.stack(imgs_list, axis=0)
                lo, hi = float(np.percentile(raw_stack, 0.5)), float(np.percentile(raw_stack, 99.5))
                imgs_norm = np.clip((raw_stack - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                Ms_arr = np.stack(Ms_list, axis=0)
                centers = np.stack([av.camera_center_from_m3x4(m) for m in Ms_arr], axis=0)
                scene_extrinsics[scene] = Ms_arr
                stem_to_idx = {s: i for i, s in enumerate(stems)}
                rend_cpu = av.PlanarAOSRenderer(imgs_norm, Ms_arr, K, device="cpu")

                sc_vp_ids = sorted(k for k, v in vp_focal.items() if v["scene"] == scene)
                for vp_id in sc_vp_ids:
                    finfo = vp_focal[vp_id]
                    stem = "_".join(vp_id.split("_")[3:])
                    ref_idx = stem_to_idx[stem]
                    lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                    if lbl_entry not in znames:
                        raise FileNotFoundError(f"Missing YOLO.zip label: {lbl_entry}")
                    gts = parse_yolo_txt_to_gts(zf.read(lbl_entry).decode("utf-8", errors="replace"), vp_id, 512, 512)

                    # Exact matched R=3.5 N=32 view set + nested N={4,8,16} + decoupled R={2.0,5.5} @ N=16
                    idx_r35_n32, meta_n32 = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=3.5, max_views=32, ref_index=ref_idx)
                    idx_r20_n16, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=2.0, max_views=16, ref_index=ref_idx)
                    idx_r55_n16, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=5.5, max_views=16, ref_index=ref_idx)
                    view_sets = {
                        ("R35", 32): idx_r35_n32,
                        ("R35", 16): nested_subset_views(idx_r35_n32, centers, ref_idx, 16),
                        ("R35", 8): nested_subset_views(idx_r35_n32, centers, ref_idx, 8),
                        ("R35", 4): nested_subset_views(idx_r35_n32, centers, ref_idx, 4),
                        ("R20", 16): idx_r20_n16,
                        ("R55", 16): idx_r55_n16,
                    }

                    # Cache uint8 normalized source frames for all views used by this viewpoint
                    used_union = sorted({int(i) for arr in view_sets.values() for i in arr})
                    for ui in used_union:
                        fkey = f"{scene}:{ui:04d}"
                        if fkey not in frame_uint8:
                            frame_uint8[fkey] = av.normalize_integral_to_uint8(imgs_norm[ui], None, mode="minmax")

                    # Load exact MR-18C reconstructed baseline images for A, B, C1, C2
                    for _, mr18c_arm in BASELINE_ARMS:
                        bkey = f"{mr18c_arm}:{vp_id}"
                        img_p = mr18c_recon_root / mr18c_arm / f"{vp_id}.png"
                        if not img_p.is_file():
                            raise FileNotFoundError(f"Missing MR-18C baseline image: {img_p}")
                        baseline_uint8[bkey] = np.asarray(Image.open(img_p).convert("L"), dtype=np.uint8)

                    # Compute or load MR-18C Kurmi 3-DoF pose corrections on R=3.5 N=32 (anchor ref_idx frozen!)
                    if vp_id not in pose_cache:
                        cfg = apc.PoseCorrectionConfig(
                            mode="kurmi_3dof", solver="nelder_mead", passes=1, opt_stride=4,
                            max_trans_xy=0.55, max_rot_z_deg=3.5, reg_trans=5e-4, reg_rot_deg=1e-5, nelder_mead_maxfev=45,
                        )
                        pres = apc.optimize_camera_poses_aos(
                            rend_cpu, Ms_arr[ref_idx],
                            distance_d=finfo["d_opt"], tilt_x_deg=finfo["tx_opt"], tilt_y_deg=finfo["ty_opt"],
                            view_indices=idx_r35_n32, anchor_index=ref_idx, config=cfg,
                        )
                        corr_map = {str(int(v)): pres.corrected_extrinsics[int(v)].tolist() for v in idx_r35_n32}
                        pose_cache[vp_id] = {
                            "opt_ms": round(float(pres.opt_ms), 2),
                            "mean_dt": round(float(pres.mean_delta_trans_3d), 4),
                            "mean_dr": round(float(pres.mean_delta_rot_deg), 4),
                            "corrected_extrinsics": corr_map,
                        }

                    # Build pose-corrected scene extrinsics copy for this viewpoint
                    corr_Ms = Ms_arr.copy()
                    for k_idx, m_val in pose_cache[vp_id]["corrected_extrinsics"].items():
                        corr_Ms[int(k_idx)] = np.asarray(m_val, dtype=np.float64)

                    vp_list.append({
                        "vp_id": vp_id, "split": split, "scene": scene, "is_empty": is_empty,
                        "ref_idx": int(ref_idx), "gts": gts,
                        "d_opt": finfo["d_opt"], "tx_opt": finfo["tx_opt"], "ty_opt": finfo["ty_opt"],
                        "view_sets": view_sets, "orig_Ms": Ms_arr, "corr_Ms": corr_Ms,
                        "pose_opt_ms": pose_cache[vp_id]["opt_ms"],
                    })
        pose_cache_path.write_text(json.dumps(pose_cache), encoding="utf-8")
        print(f"  Loaded {len(vp_list)} viewpoints ({sum(len(v['gts']) for v in vp_list)} GT), {len(frame_uint8)} unique source frames.", flush=True)

        # 3. Cached independent source-view & baseline inference
        print("[3/5] Running/loading cached independent detections across 6 fixed thermal models...", flush=True)
        src_preds_all, base_preds_all, runtime_stats = run_or_load_all_model_caches(
            frame_uint8=frame_uint8,
            baseline_uint8=baseline_uint8,
            outputs_root=out_root,
            cache_dir=cache_dir,
            device=device,
            yolo_python=args.yolo_python,
        )

        # 4. Evaluate Methods A–G across all 6 detectors, view counts, aperture radii, pose modes, & box projections
        print("[4/5] Evaluating geometric multi-view fusion matrix & scene-disjoint LOSO...", flush=True)
        overall_rows: list[dict[str, Any]] = []
        loso_rows: list[dict[str, Any]] = []
        per_scene_rows: list[dict[str, Any]] = []
        qual_data: dict[str, Any] = {}

        # Define fusion arm grid
        fusion_arms: list[dict[str, Any]] = []
        for n in (4, 8, 16, 32):
            for mcode, prefix, rescue_flag in [
                ("D_proj_nms", "D_proj_nms", False),
                ("E_proj_wbf", "E_proj_wbf", False),
                ("F_mv_consensus", "F_cons_strict", False),
                ("F_mv_consensus", "F_cons_rescue", True),
                ("G_vis_geom_fusion", "G_vis_geom", True),
            ]:
                fusion_arms.append({
                    "arm_id": f"{prefix}_N{n}_R35_orig_ctr", "method": mcode, "N": n, "R": 3.5, "R_tag": "R35",
                    "pose": "orig", "proj": "center_scale", "use_rescue": rescue_flag,
                })
        # Pose-corrected comparison at N=16 and N=32 + corners vs center_scale at N=16 + aperture R={2.0,5.5} at N=16
        for n in (16, 32):
            for mcode, prefix, rescue_flag in [
                ("E_proj_wbf", "E_proj_wbf", False),
                ("F_mv_consensus", "F_cons_rescue", True),
                ("G_vis_geom_fusion", "G_vis_geom", True),
            ]:
                fusion_arms.append({
                    "arm_id": f"{prefix}_N{n}_R35_pose_ctr", "method": mcode, "N": n, "R": 3.5, "R_tag": "R35",
                    "pose": "pose_corr", "proj": "center_scale", "use_rescue": rescue_flag,
                })
        for mcode, prefix, rescue_flag in [
            ("D_proj_nms", "D_proj_nms", False),
            ("E_proj_wbf", "E_proj_wbf", False),
            ("F_mv_consensus", "F_cons_rescue", True),
            ("G_vis_geom_fusion", "G_vis_geom", True),
        ]:
            fusion_arms.append({
                "arm_id": f"{prefix}_N16_R35_orig_cor", "method": mcode, "N": 16, "R": 3.5, "R_tag": "R35",
                "pose": "orig", "proj": "corners", "use_rescue": rescue_flag,
            })
        for rval, rtag in ((2.0, "R20"), (5.5, "R55")):
            for mcode, prefix, rescue_flag in [
                ("E_proj_wbf", "E_proj_wbf", False),
                ("F_mv_consensus", "F_cons_rescue", True),
                ("G_vis_geom_fusion", "G_vis_geom", True),
            ]:
                fusion_arms.append({
                    "arm_id": f"{prefix}_N16_{rtag}_orig_ctr", "method": mcode, "N": 16, "R": rval, "R_tag": rtag,
                    "pose": "orig", "proj": "center_scale", "use_rescue": rescue_flag,
                })

        vp_ids_all = [v["vp_id"] for v in vp_list]
        all_gt_flat = [g for v in vp_list for g in v["gts"]]

        for mname, spec in MODEL_SPECS.items():
            det_ms = float(runtime_stats[mname]["ms_per_image"])
            src_thr = float(spec["source_thr"])
            conf_floor = float(spec["conf_floor"])
            rescue_thr = float(spec["rescue_thr"])

            # Map predictions for baselines A, B, C1, C2
            model_arm_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
            for aid, mr18c_arm in BASELINE_ARMS:
                model_arm_preds[aid] = {
                    v["vp_id"]: base_preds_all[mname][f"{mr18c_arm}:{v['vp_id']}"]
                    for v in vp_list
                }

            # Reference matched GT sets for A_single_ref
            a_all_p = [EvaluationPrediction(vid, list(p.box), float(p.confidence)) for vid in vp_ids_all for p in model_arm_preds["A_single_ref"][vid]]
            ref_m25 = _matched_gt_set(all_gt_flat, a_all_p, vp_ids_all, src_thr, 0.25)
            ref_m50 = _matched_gt_set(all_gt_flat, a_all_p, vp_ids_all, src_thr, 0.50)

            for aid, mr18c_arm in BASELINE_ARMS:
                n_est = 1 if aid == "A_single_ref" else (32 if "N32" in aid else 96)
                pose_ms = float(np.mean([v["pose_opt_ms"] for v in vp_list])) if "posecorr" in aid else 0.0
                render_ms = 0.0 if n_est == 1 else (12.0 if n_est == 32 else 30.0)
                lat = det_ms + render_ms + pose_ms
                ev = evaluate_prediction_set(
                    vp_list=vp_list, preds_by_vp=model_arm_preds[aid], conf_thr=src_thr,
                    ref_matched25=ref_m25, ref_matched50=ref_m50, latency_ms_vp=lat,
                )
                overall_rows.append({
                    "model": mname, "arm_id": aid, "method": aid, "N": n_est,
                    "R": 0.0 if n_est == 1 else (3.5 if n_est == 32 else 5.5),
                    "pose": "pose_corr" if "posecorr" in aid else ("single" if n_est == 1 else "orig"),
                    "proj": "image_level", **ev,
                })

            # Evaluate all geometric detection-level fusion arms
            for fa in fusion_arms:
                aid = fa["arm_id"]
                pmap: dict[str, list[EvaluationPrediction]] = {}
                t_fuse_ms = 0.0
                for v in vp_list:
                    sc = v["scene"]
                    v_indices = v["view_sets"][(fa["R_tag"], fa["N"])]
                    Ms = v["corr_Ms"] if fa["pose"] == "pose_corr" else v["orig_Ms"]
                    per_v = {int(vi): src_preds_all[mname][f"{sc}:{int(vi):04d}"] for vi in v_indices}
                    tf0 = time.perf_counter()
                    proj = project_multiview_detections(
                        per_v, v_indices, Ms, v["ref_idx"], K,
                        distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                        projection_mode=fa["proj"], source_conf_floor=conf_floor,
                    )
                    fused, _ = fuse_projected_detections(
                        proj, image_id=v["vp_id"], method=fa["method"],
                        all_view_indices=v_indices, extrinsics_m3x4=Ms, ref_index=v["ref_idx"], K=K,
                        distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                        assoc_iou=0.25, center_dist_px=18.0, baseline_length_scale=0.65,
                        min_distinct_views=2,
                        single_view_rescue_conf=(rescue_thr if fa["use_rescue"] else None),
                    )
                    t_fuse_ms += (time.perf_counter() - tf0) * 1000.0
                    pmap[v["vp_id"]] = fused

                    # Capture one clean qualitative example for dino_unet_pseudo_16c7 on O2 first viewpoint
                    if mname == "dino_unet_pseudo_16c7" and aid == "G_vis_geom_N16_R35_orig_ctr" and v["scene"] == "O2" and "pos_example" not in qual_data:
                        nbr_idx = int(v_indices[-1]) if int(v_indices[-1]) != v["ref_idx"] else int(v_indices[0])
                        c_ref = av.camera_center_from_m3x4(Ms[v["ref_idx"]])
                        c_nbr = av.camera_center_from_m3x4(Ms[nbr_idx])
                        qual_data["pos_example"] = {
                            "model": MODEL_SPECS[mname]["display"],
                            "vp_id": v["vp_id"],
                            "ref_img": frame_uint8[f"{sc}:{v['ref_idx']:04d}"],
                            "nbr_img": frame_uint8[f"{sc}:{nbr_idx:04d}"],
                            "nbr_baseline": float(np.linalg.norm(c_nbr[:2] - c_ref[:2])),
                            "gts": [g.box for g in v["gts"]],
                            "ref_dets": [(p.box, p.confidence) for p in per_v[v["ref_idx"]] if p.confidence >= src_thr],
                            "nbr_dets": [(p.box, p.confidence) for p in per_v[nbr_idx] if p.confidence >= src_thr],
                            "proj_boxes": [d.box_ref for d in proj if d.confidence >= src_thr * 0.85],
                            "fused_dets": [(p.box, p.confidence) for p in fused[:8]],
                        }

                model_arm_preds[aid] = pmap
                pose_ms = float(np.mean([v["pose_opt_ms"] for v in vp_list])) if fa["pose"] == "pose_corr" else 0.0
                lat_vp = fa["N"] * det_ms + (t_fuse_ms / len(vp_list)) + pose_ms
                ev = evaluate_prediction_set(
                    vp_list=vp_list, preds_by_vp=pmap, conf_thr=src_thr,
                    ref_matched25=ref_m25, ref_matched50=ref_m50, latency_ms_vp=lat_vp,
                )
                overall_rows.append({
                    "model": mname, "arm_id": aid, "method": fa["method"], "N": fa["N"], "R": fa["R"],
                    "pose": fa["pose"], "proj": fa["proj"], **ev,
                })

            # Scene-disjoint calibration: TRAIN7 -> VALID/O6 AND 6-Fold LOSO (positive scenes O1-O6)
            # Compare best calibration-selected detection-level fusion (D-G) vs A (single) and C (pose-corr integral)
            det_fusion_pool = {k: model_arm_preds[k] for k in model_arm_preds if k.startswith(("D_", "E_", "F_", "G_"))}
            int_pool = {k: model_arm_preds[k] for k in ("B_integral_uncorr_N32", "C1_integral_posecorr_N32", "C2_integral_posecorr_N96")}
            single_pool = {"A_single_ref": model_arm_preds["A_single_ref"]}

            # 1) TRAIN7 (O1..O5 + F8 + F10) -> VALID/O6
            train7 = [v for v in vp_list if v["scene"] != "O6"]
            val_o6 = [v for v in vp_list if v["scene"] == "O6"]
            for fam_lbl, pool in [("Single_A", single_pool), ("Integral_BC", int_pool), ("DetFusion_DG", det_fusion_pool)]:
                for budget in (0.425, 0.30):
                    sel_arm, sel_thr, cal_r, cal_fp = select_best_arm_and_thr_on_cal(train7, pool, fp_budget=budget, iou_thr=0.25)
                    ev_o6 = evaluate_sar_detection_suite(
                        [g for v in val_o6 for g in v["gts"]],
                        [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in val_o6 for p in pool[sel_arm][v["vp_id"]]],
                        [v["vp_id"] for v in val_o6],
                        confidence_threshold=sel_thr,
                    )
                    loso_rows.append({
                        "model": mname, "protocol": "TRAIN7_to_VALID_O6", "budget": budget,
                        "arm_family": fam_lbl, "selected_arm": sel_arm, "selected_thr": round(sel_thr, 4),
                        "cal_R25": round(cal_r, 4), "cal_FP25": round(cal_fp, 4),
                        "eval_R25": round(ev_o6["operating_by_iou"]["iou25"]["recall"], 4),
                        "eval_FP25": round(ev_o6["operating_by_iou"]["iou25"]["fp_per_image"], 4),
                        "eval_R50": round(ev_o6["operating_by_iou"]["iou50"]["recall"], 4),
                        "eval_FP50": round(ev_o6["operating_by_iou"]["iou50"]["fp_per_image"], 4),
                        "eval_AP25": round(ev_o6["ap_by_iou"]["AP25"], 4),
                        "eval_AP50": round(ev_o6["ap_by_iou"]["AP50"], 4),
                        "eval_FROC25_0425": round(ev_o6["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"], 4),
                    })

            # 2) 6-Fold Leave-One-Scene-Out across positive scenes O1..O6 (empty F8/F10 always in cal split)
            pos_scenes = ("O1", "O2", "O3", "O4", "O5", "O6")
            for fam_lbl, pool in [("Single_A", single_pool), ("Integral_BC", int_pool), ("DetFusion_DG", det_fusion_pool)]:
                fold_metrics = []
                sel_arms_fold = []
                for held in pos_scenes:
                    cal_s = [v for v in vp_list if v["scene"] != held]
                    eval_s = [v for v in vp_list if v["scene"] == held]
                    sa, st, _, _ = select_best_arm_and_thr_on_cal(cal_s, pool, fp_budget=0.425, iou_thr=0.25)
                    sel_arms_fold.append(sa)
                    evs = evaluate_sar_detection_suite(
                        [g for v in eval_s for g in v["gts"]],
                        [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in eval_s for p in pool[sa][v["vp_id"]]],
                        [v["vp_id"] for v in eval_s],
                        confidence_threshold=st,
                    )
                    fold_metrics.append({
                        "R25": evs["operating_by_iou"]["iou25"]["recall"],
                        "FP25": evs["operating_by_iou"]["iou25"]["fp_per_image"],
                        "R50": evs["operating_by_iou"]["iou50"]["recall"],
                        "FP50": evs["operating_by_iou"]["iou50"]["fp_per_image"],
                        "AP25": evs["ap_by_iou"]["AP25"],
                        "AP50": evs["ap_by_iou"]["AP50"],
                        "FROC25": evs["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"],
                    })
                loso_rows.append({
                    "model": mname, "protocol": "6fold_LOSO_mean", "budget": 0.425,
                    "arm_family": fam_lbl, "selected_arm": max(set(sel_arms_fold), key=sel_arms_fold.count),
                    "selected_thr": None, "cal_R25": None, "cal_FP25": None,
                    "eval_R25": round(float(np.mean([f["R25"] for f in fold_metrics])), 4),
                    "eval_FP25": round(float(np.mean([f["FP25"] for f in fold_metrics])), 4),
                    "eval_R50": round(float(np.mean([f["R50"] for f in fold_metrics])), 4),
                    "eval_FP50": round(float(np.mean([f["FP50"] for f in fold_metrics])), 4),
                    "eval_AP25": round(float(np.mean([f["AP25"] for f in fold_metrics])), 4),
                    "eval_AP50": round(float(np.mean([f["AP50"] for f in fold_metrics])), 4),
                    "eval_FROC25_0425": round(float(np.mean([f["FROC25"] for f in fold_metrics])), 4),
                })

            # Per-scene summary for key arms (A, C2, G_N16)
            for aid in ("A_single_ref", "C2_integral_posecorr_N96", "G_vis_geom_N16_R35_orig_ctr"):
                for _, sc, is_emp in NON_TEST_SCENES:
                    sc_vps = [v for v in vp_list if v["scene"] == sc]
                    evs = evaluate_sar_detection_suite(
                        [g for v in sc_vps for g in v["gts"]],
                        [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in sc_vps for p in model_arm_preds[aid][v["vp_id"]]],
                        [v["vp_id"] for v in sc_vps],
                        confidence_threshold=src_thr,
                    )
                    per_scene_rows.append({
                        "model": mname, "arm_id": aid, "scene": sc, "is_empty": is_emp,
                        "R25": round(evs["operating_by_iou"]["iou25"]["recall"], 4) if not is_emp else None,
                        "FP25_img": round(evs["operating_by_iou"]["iou25"]["fp_per_image"], 4),
                        "R50": round(evs["operating_by_iou"]["iou50"]["recall"], 4) if not is_emp else None,
                        "FP50_img": round(evs["operating_by_iou"]["iou50"]["fp_per_image"], 4),
                        "AP25": round(evs["ap_by_iou"]["AP25"], 4) if not is_emp else None,
                    })

        # 5. Visualizations, workbook, sanitized exports & online W&B
        print("[5/5] Generating visualizations, 55-sheet workbook, and online W&B logs...", flush=True)
        charts = generate_visualizations(vis_dir, syn_agg, syn_diag["projection_diagnostics"], overall_rows, qual_data)
        wb_out = args.output_dir / "LogXY_Benchmark_20261212_mr25.xlsx"
        n_sheets = update_workbook(args.workbook_in, wb_out, overall_rows, loso_rows, syn_agg)

        repo_bench = args.repo_root / "docs" / "benchmarks"
        for tdir, sfx in [(args.output_dir, ""), (repo_bench, "_2026-12-12")]:
            write_csv(tdir / f"mr25_synthetic_geometry{sfx}.csv", syn_agg)
            write_csv(tdir / f"mr25_overall_multiview_sar{sfx}.csv", overall_rows)
            write_csv(tdir / f"mr25_scene_disjoint_loso{sfx}.csv", loso_rows)
            write_csv(tdir / f"mr25_per_scene_sar{sfx}.csv", per_scene_rows)

        aggregate = {
            "phase": "MR-25 Geometric Multi-View Person Detection and Detection-Level Fusion",
            "date": "2026-12-12",
            "protected_test_excluded": True,
            "retraining_performed": False,
            "n_viewpoints": len(vp_list),
            "n_reference_gt_annotations": sum(len(v["gts"]) for v in vp_list),
            "unique_source_frames_cached": len(frame_uint8),
            "runtime_seconds": round(time.perf_counter() - t0, 2),
            "model_runtime_and_hashes": runtime_stats,
            "synthetic_summary": syn_agg,
            "synthetic_projection_diagnostics": syn_diag["projection_diagnostics"],
            "overall_rows": overall_rows,
            "scene_disjoint_loso_rows": loso_rows,
            "per_scene_rows": per_scene_rows,
            "visualizations_count": len(charts),
            "visualizations": charts,
            "workbook_sheets": n_sheets,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
        }
        (args.output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
        (repo_bench / "mr25_geometric_multiview_detection_2026-12-12.json").write_text(
            json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
        )

        # Online W&B aggregate tables & native charts (zero raw media/datasets/checkpoints/predictions)
        t_ov = tracker.log_table("mr25_overall_multiview_sar", columns=list(overall_rows[0].keys()), rows=[[r[k] for k in overall_rows[0].keys()] for r in overall_rows])
        t_lo = tracker.log_table("mr25_scene_disjoint_loso", columns=list(loso_rows[0].keys()), rows=[[r[k] for k in loso_rows[0].keys()] for r in loso_rows])
        t_sy = tracker.log_table("mr25_synthetic_geometry", columns=list(syn_agg[0].keys()), rows=[[r[k] for k in syn_agg[0].keys()] for r in syn_agg])
        tracker.log_native_bar("mr25_froc25_by_arm", t_ov, label="arm_id", value="FROC25_0425", title="MR-25 FROC@IoU25 (0.425 FP/img) by Method/Arm")
        tracker.log_native_bar("mr25_ap25_by_arm", t_ov, label="arm_id", value="AP25", title="MR-25 AP25 by Method/Arm")
        tracker.log_native_bar("mr25_loso_froc25", t_lo, label="arm_family", value="eval_FROC25_0425", title="MR-25 Scene-Disjoint LOSO FROC@IoU25")
        tracker.log_native_bar("mr25_syn_r25", t_sy, label="method", value="R25", title="MR-25 Synthetic Multi-View Recall@IoU25")

        rmap = {(r["model"], r["arm_id"]): r for r in overall_rows}
        tracker.update_summary({
            "n_viewpoints": len(vp_list),
            "unique_source_frames": len(frame_uint8),
            "workbook_sheets": n_sheets,
            "runtime_seconds": aggregate["runtime_seconds"],
            "dino_pseudo/A_FROC25": rmap[("dino_unet_pseudo_16c7", "A_single_ref")]["FROC25_0425"],
            "dino_pseudo/C2_FROC25": rmap[("dino_unet_pseudo_16c7", "C2_integral_posecorr_N96")]["FROC25_0425"],
            "dino_pseudo/G_N16_FROC25": rmap[("dino_unet_pseudo_16c7", "G_vis_geom_N16_R35_orig_ctr")]["FROC25_0425"],
            "lora/A_FROC25": rmap[("thermal_lora_full_mvr", "A_single_ref")]["FROC25_0425"],
            "lora/G_N16_FROC25": rmap[("thermal_lora_full_mvr", "G_vis_geom_N16_R35_orig_ctr")]["FROC25_0425"],
            "yolo/A_FROC25": rmap[("thermal_yolo11s", "A_single_ref")]["FROC25_0425"],
            "yolo/G_N16_FROC25": rmap[("thermal_yolo11s", "G_vis_geom_N16_R35_orig_ctr")]["FROC25_0425"],
        })
        print(f"[MR-25] COMPLETE in {aggregate['runtime_seconds']:.1f}s | {n_sheets} workbook sheets | W&B: {tracker.run_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
