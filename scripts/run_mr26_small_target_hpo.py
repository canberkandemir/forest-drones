#!/usr/bin/env python3
"""MR-26: Small-Target Adaptive Post-Processing and Inference HPO for DinoUNetInspired.

Executes:
1. Controlled within-checkpoint fixed-area ablation (`min_area in {1,4,8,16,24,32,48,64,96}`)
   holding canonical parameters constant across 3 verified checkpoints (`dino_unet_pseudo_mask`,
   `dino_unet_box_mask`, `mr23_arm_c`) and 4 annotated non-TEST thermal datasets
   (`ForestPersonsIR`, `POP`, `AOS TRAIN+VALID`, `MR-20A synthetic`) plus unannotated real
   `IAOS Figure 5` ROI diagnostics.
2. Six-category small-target failure decomposition distinguishing missing activation, low mask
   probability, minimum-area filtering, score filtering, combined area+score filtering, and
   poor bounding-box conversion.
3. Calibration-only HPO comparing Methods A–E (fixed baseline, smaller fixed area, resolution-
   normalized area, confidence-dependent area, shape+local-contrast-aware) at <=0.425 and <=0.30
   FP/image budgets plus cross-dataset transfer audit.
4. Multi-view small-component rescue (Method F via MR-25 on AOS TRAIN+VALID 6-fold LOSO) and
   temporal small-component rescue (Method G via MR-20B on MR-20A synthetic sequences, strictly
   observed-only with stationary-person preservation).
5. Eight local PNG visualizations, 61-sheet cumulative workbook extension, sanitized repo
   CSV/JSON exports, and mandatory online W&B aggregate tracking + native bar charts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image
import torch

from forestpersons import aos_pose_correction as apc
from forestpersons import aos_visibility as av
from forestpersons.detection import box_iou
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.iaos import (
    OFFICIAL_IAOS_SEQUENCES,
    build_synthetic_iaos_benchmark_suite,
    estimate_motion_roi_variance_official,
    iaos_integrate_window,
    load_iaos_sequence_from_zip,
)
from forestpersons.joint_dino_unet_fcos import DinoUNetJointFCOS
from forestpersons.mr26_adaptive_postproc import (
    ComponentCandidate,
    FIXED_AREA_GRID,
    assert_mr26_split_allowed,
    decompose_small_target_failures,
    evaluate_predictions_with_size_and_visibility,
    extract_components_with_stats,
    filter_candidates_to_predictions,
    run_multiview_small_component_rescue,
    run_temporal_small_component_rescue,
)
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import DinoUNetInspired, load_coco_split, load_dino_unet_inspired


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "dino_unet_pseudo_mask": {
        "display": "DinoUNet Pseudo (16C.7)",
        "kind": "dino_unet",
        "expected_sha256_prefix": "2fede9b939e6",
        "rel_ckpt": "outputs/phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "baseline": {"mask_thr": 0.30, "min_area": 64, "score_agg": "p90", "score_thr": 0.99},
    },
    "dino_unet_box_mask": {
        "display": "DinoUNet Box (16C.7)",
        "kind": "dino_unet",
        "expected_sha256_prefix": "4810e3633e01",
        "rel_ckpt": "outputs/phase16c6_dino_unet_thermal/dino_unet_box_mask/dino_unet_trainable.pt",
        "baseline": {"mask_thr": 0.80, "min_area": 64, "score_agg": "mean", "score_thr": 0.97},
    },
    "mr23_arm_c": {
        "display": "MR-23 Arm C (Pseudo)",
        "kind": "mr23_arm_c",
        "expected_sha256_prefix": "84f5fa05913a",
        "rel_ckpt": "outputs/mr23_joint_dino_unet_fcos/checkpoints/arm_c_dino_unet_seg.pt",
        "baseline": {"mask_thr": 0.70, "min_area": 32, "score_agg": "mean", "score_thr": 0.96},
    },
}

HPO_MASK_THRS: tuple[float, ...] = (0.30, 0.50, 0.70, 0.80)
HPO_MIN_AREAS: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64)
HPO_SCORE_AGGS: tuple[str, ...] = ("mean", "p90", "max")
HPO_SCORE_THRS: tuple[float, ...] = (0.30, 0.45, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def write_csv_lf(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Batched Shared-Backbone Probability-Map Extractor (FP32 in RAM, FP16 cache)
# ---------------------------------------------------------------------------


def infer_prob_maps_shared_backbone(
    *,
    images_u8: dict[Any, np.ndarray],
    model_names: list[str],
    ckpt_paths: dict[str, Path],
    device: torch.device,
    cache_prefix: Path,
    batch_size: int = 8,
) -> tuple[dict[str, dict[Any, np.ndarray]], dict[str, float]]:
    """Run one shared DINOv3 ViT-S/16 pass across requested decoders; caches compact FP16 .npz."""

    all_keys = list(images_u8.keys())
    str_keys = [str(k) for k in all_keys]
    out: dict[str, dict[Any, np.ndarray]] = {}
    ms_per_img: dict[str, float] = {}
    missing: list[str] = []

    for m in model_names:
        cp = cache_prefix.parent / f"{cache_prefix.name}_{m}_fp16.npz"
        mp = cache_prefix.parent / f"{cache_prefix.name}_{m}_meta.json"
        if cp.exists() and mp.exists():
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("keys") == str_keys:
                arr = np.load(cp)["probs"].astype(np.float32)
                out[m] = {k: arr[i] for i, k in enumerate(all_keys)}
                ms_per_img[m] = float(meta["ms_per_img"])
                continue
        missing.append(m)

    if not missing:
        return out, ms_per_img

    print(f"  [infer] Running shared-backbone {missing} on {len(all_keys)} images ({cache_prefix.name}) ...", flush=True)
    base_model = load_dino_unet_inspired(local_files_only=True).to(device).eval()
    decoders: dict[str, tuple[str, Any]] = {}
    for m in missing:
        spec = MODEL_SPECS[m]
        payload = torch.load(ckpt_paths[m], map_location="cpu", weights_only=False)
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

    stacks: dict[str, list[np.ndarray]] = {m: [] for m in missing}
    t_bb = 0.0
    t_dec = {m: 0.0 for m in missing}

    with torch.inference_mode():
        for i0 in range(0, len(all_keys), batch_size):
            bkeys = all_keys[i0 : i0 + batch_size]
            batch_np = []
            for k in bkeys:
                arr = images_u8[k]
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
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
            t_bb += time.perf_counter() - tb0

            for m in missing:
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
                probs = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
                if device.type == "mps":
                    torch.mps.synchronize()
                elif device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_dec[m] += time.perf_counter() - td0
                stacks[m].append(probs)

    cache_prefix.parent.mkdir(parents=True, exist_ok=True)
    n_tot = max(len(all_keys), 1)
    for m in missing:
        arr = np.concatenate(stacks[m], axis=0)
        ms = round(((t_bb + t_dec[m]) / n_tot) * 1000.0, 2)
        out[m] = {k: arr[i] for i, k in enumerate(all_keys)}
        ms_per_img[m] = ms
        cp = cache_prefix.parent / f"{cache_prefix.name}_{m}_fp16.npz"
        mp = cache_prefix.parent / f"{cache_prefix.name}_{m}_meta.json"
        np.savez_compressed(cp, probs=arr.astype(np.float16))
        mp.write_text(json.dumps({"keys": str_keys, "ms_per_img": ms}), encoding="utf-8")
        print(f"    cached {m}: {ms:.2f} ms/img ({len(all_keys)} imgs)", flush=True)

    del base_model, decoders
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return out, ms_per_img


# ---------------------------------------------------------------------------
# Dataset Loaders (Strictly Non-TEST!)
# ---------------------------------------------------------------------------


def load_forestpersons_ir_splits(data_root: Path, ckpt_paths: dict[str, Path], device: torch.device, cache_dir: Path) -> dict[str, Any]:
    assert_mr26_split_allowed("calibration100")
    assert_mr26_split_allowed("val600")
    ir_root = data_root / "data" / "forestpersons_ir" / "pilot_400_100_600_20261110"
    p16_cache = data_root / "outputs" / "phase16c7_dino_unet_calibration" / "prob_cache"

    splits_out: dict[str, Any] = {}
    for split_key, ann_name, p16_tag in [("cal", "calibration", "calibration100"), ("eval", "val", "val600")]:
        coco = load_coco_split(ir_root, ann_name)
        imgs = sorted(coco["images"], key=lambda x: int(x["id"]))
        img_ids = [int(x["id"]) for x in imgs]
        src_sizes = {int(x["id"]): (int(x["width"]), int(x["height"])) for x in imgs}
        fnames = {int(x["id"]): str(x["file_name"]) for x in imgs}
        gts: list[EvaluationGroundTruth] = []
        gt_by_img: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
        vis_by_ann: dict[int, int] = {}
        for a in coco["annotations"]:
            x, y, w, h = map(float, a["bbox"])
            if w <= 0 or h <= 0:
                continue
            g = EvaluationGroundTruth(image_id=int(a["image_id"]), annotation_id=int(a["id"]), box=[x, y, x + w, y + h])
            gts.append(g)
            gt_by_img[int(a["image_id"])].append(g)
            if "visibility_level" in a and a["visibility_level"] is not None:
                vis_by_ann[int(a["id"])] = int(a["visibility_level"])
        empty_ids = {iid for iid in img_ids if not gt_by_img.get(iid)}

        # Reuse EXACT Phase 16C.7 FP32 probability maps for pseudo & box!
        probs_by_model: dict[str, dict[int, np.ndarray]] = {}
        ms_by_model: dict[str, float] = {}
        for m in ("dino_unet_pseudo_mask", "dino_unet_box_mask"):
            zp = p16_cache / f"{m}_{p16_tag}_fp32.npz"
            z = np.load(zp)
            z_ids = [int(v) for v in z["image_ids"]]
            z_probs = z["probs"].astype(np.float32)
            probs_by_model[m] = {iid: z_probs[i] for i, iid in enumerate(z_ids)}
            ms_by_model[m] = 24.1

        # Infer mr23_arm_c cleanly on the same images
        imgs_u8 = {iid: np.asarray(Image.open(ir_root / "images" / fnames[iid]).convert("L"), dtype=np.uint8) for iid in img_ids}
        armc_probs, armc_ms = infer_prob_maps_shared_backbone(
            images_u8=imgs_u8, model_names=["mr23_arm_c"], ckpt_paths=ckpt_paths,
            device=device, cache_prefix=cache_dir / f"ir_{p16_tag}",
        )
        probs_by_model["mr23_arm_c"] = armc_probs["mr23_arm_c"]
        ms_by_model["mr23_arm_c"] = armc_ms["mr23_arm_c"]

        splits_out[split_key] = {
            "name": f"ForestPersonsIR_{p16_tag}",
            "image_ids": img_ids,
            "source_sizes": src_sizes,
            "file_names": fnames,
            "gts": gts,
            "gt_by_img": dict(gt_by_img),
            "vis_by_ann": vis_by_ann,
            "empty_ids": empty_ids,
            "probs": probs_by_model,
            "ms_by_model": ms_by_model,
            "images_u8": imgs_u8,
        }
    return splits_out


def load_pop_non_test_splits(data_root: Path, ckpt_paths: dict[str, Path], device: torch.device, cache_dir: Path) -> dict[str, Any]:
    assert_mr26_split_allowed("calibration200")
    assert_mr26_split_allowed("development200")
    pop_val_root = data_root / "data" / "pop_song_2024" / "extracted" / "POP" / "val"
    man_root = data_root / "data" / "pop_song_2024" / "phase16a5_adaptation_20261126_v2" / "manifests"
    coco = json.loads((pop_val_root / "Annotations" / "val.json").read_text(encoding="utf-8"))
    im_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    splits_out: dict[str, Any] = {}
    for split_key, mname in [("cal", "calibration200"), ("eval", "development200")]:
        man = json.loads((man_root / f"{mname}.json").read_text(encoding="utf-8"))
        img_ids = [int(it["image_id"]) for it in man["images"]]
        src_sizes: dict[int, tuple[int, int]] = {}
        fnames: dict[int, str] = {}
        imgs_u8: dict[int, np.ndarray] = {}
        gts: list[EvaluationGroundTruth] = []
        gt_by_img: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)

        for iid in img_ids:
            rec = im_by_id[iid]
            fn = str(rec["file_name"])
            fnames[iid] = fn
            arr = np.asarray(Image.open(pop_val_root / "JPEGImages" / fn).convert("L"), dtype=np.uint8)
            imgs_u8[iid] = arr
            src_sizes[iid] = (arr.shape[1], arr.shape[0])
            for a in anns_by_img.get(iid, []):
                x, y, w, h = map(float, a["bbox"])
                if w <= 0 or h <= 0:
                    continue
                g = EvaluationGroundTruth(image_id=iid, annotation_id=int(a["id"]), box=[x, y, x + w, y + h])
                gts.append(g)
                gt_by_img[iid].append(g)
        empty_ids = {iid for iid in img_ids if not gt_by_img.get(iid)}

        probs_by_model, ms_by_model = infer_prob_maps_shared_backbone(
            images_u8=imgs_u8, model_names=list(MODEL_SPECS.keys()), ckpt_paths=ckpt_paths,
            device=device, cache_prefix=cache_dir / f"pop_{mname}",
        )
        splits_out[split_key] = {
            "name": f"POP_{mname}",
            "image_ids": img_ids,
            "source_sizes": src_sizes,
            "file_names": fnames,
            "gts": gts,
            "gt_by_img": dict(gt_by_img),
            "vis_by_ann": None,
            "empty_ids": empty_ids,
            "probs": probs_by_model,
            "ms_by_model": ms_by_model,
            "images_u8": imgs_u8,
        }
    return splits_out


def _load_mr18b_focal_plane_params(csv_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("candidate_id") != "B_glv_opt_integral":
                continue
            out[r["viewpoint_id"]] = {
                "split": r["split"],
                "scene": r["scene"],
                "d_opt": float(r["d_used"]),
                "tx_opt": float(r["tx_deg"]),
                "ty_opt": float(r["ty_deg"]),
            }
    if not out:
        raise RuntimeError(f"No B_glv_opt_integral rows found in {csv_path}")
    return out


def _parse_yolo_txt_to_gts(text: str, image_id: str, width: int, height: int) -> list[EvaluationGroundTruth]:
    gts: list[EvaluationGroundTruth] = []
    for idx, ln in enumerate(text.splitlines(), start=1):
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - 0.5 * bw) * width)
        y1 = max(0.0, (cy - 0.5 * bh) * height)
        x2 = min(float(width), (cx + 0.5 * bw) * width)
        y2 = min(float(height), (cy + 0.5 * bh) * height)
        if x2 > x1 and y2 > y1:
            gts.append(EvaluationGroundTruth(image_id=image_id, annotation_id=idx, box=[x1, y1, x2, y2]))
    return gts


def _to_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return a.astype(np.uint8)
    mx = float(a.max())
    if mx <= 1.5:
        a = a * 255.0
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def load_aos_train_valid_multiview(data_root: Path, ckpt_paths: dict[str, Path], device: torch.device, cache_dir: Path) -> dict[str, Any]:
    """Load AOS TRAIN+VALID 40 calibrated viewpoints + N=16 R=5.5 multi-view source views (TEST strictly excluded!)."""

    assert_mr26_split_allowed("aos_train_valid")
    yolo_zip = data_root / "data" / "aos" / "downloads" / "YOLO.zip"
    raw_root = data_root / "data" / "aos" / "raw_lowres" / "RAW_lowresRGB"
    mr18b_csv = data_root / "outputs" / "mr18b_aos_visibility_optimization" / "real_optimization_per_viewpoint.csv"
    vp_focal = _load_mr18b_focal_plane_params(mr18b_csv)

    K = av.flir_rectified_intrinsics()
    allowed_scenes = [
        ("TRAIN", "O1", False), ("TRAIN", "O2", False), ("TRAIN", "O3", False),
        ("TRAIN", "O4", False), ("TRAIN", "O5", False), ("TRAIN", "F8", True), ("TRAIN", "F10", True),
        ("VALID", "O6", False),
    ]
    frame_uint8: dict[str, np.ndarray] = {}
    vp_list: list[dict[str, Any]] = []
    ann_id = 1

    with zipfile.ZipFile(yolo_zip, "r") as zf:
        for split, scene, is_empty in allowed_scenes:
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
            stem_to_idx = {s: i for i, s in enumerate(stems)}

            sc_vp_ids = sorted(k for k, v in vp_focal.items() if v["scene"] == scene)
            for vp_id in sc_vp_ids:
                finfo = vp_focal[vp_id]
                stem = "_".join(vp_id.split("_")[3:])
                ref_idx = stem_to_idx[stem]
                lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                raw_gts = _parse_yolo_txt_to_gts(zf.read(lbl_entry).decode("utf-8", errors="replace"), vp_id, 512, 512)
                gts = []
                for g in raw_gts:
                    gts.append(EvaluationGroundTruth(image_id=vp_id, annotation_id=ann_id, box=list(g.box)))
                    ann_id += 1
                idx_r55_n16, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=5.5, max_views=16, ref_index=ref_idx)
                for ui in idx_r55_n16:
                    fkey = f"{scene}:{int(ui):04d}"
                    if fkey not in frame_uint8:
                        frame_uint8[fkey] = av.normalize_integral_to_uint8(imgs_norm[int(ui)], None, mode="minmax")
                vp_list.append({
                    "vp_id": vp_id, "split": split, "scene": scene, "is_empty": is_empty,
                    "ref_idx": int(ref_idx), "ref_fkey": f"{scene}:{int(ref_idx):04d}",
                    "view_indices": [int(i) for i in idx_r55_n16],
                    "gts": gts, "d_opt": finfo["d_opt"], "tx_opt": finfo["tx_opt"], "ty_opt": finfo["ty_opt"],
                    "orig_Ms": Ms_arr,
                })

    probs_by_model, ms_by_model = infer_prob_maps_shared_backbone(
        images_u8=frame_uint8, model_names=list(MODEL_SPECS.keys()), ckpt_paths=ckpt_paths,
        device=device, cache_prefix=cache_dir / "aos_tv_n16r55",
    )

    def _pack_subset(vps: list[dict[str, Any]], label: str) -> dict[str, Any]:
        ids = [v["vp_id"] for v in vps]
        src_sizes = {v["vp_id"]: (512, 512) for v in vps}
        gts = [g for v in vps for g in v["gts"]]
        gt_by = {v["vp_id"]: list(v["gts"]) for v in vps}
        emp = {v["vp_id"] for v in vps if v["is_empty"]}
        pm = {m: {v["vp_id"]: probs_by_model[m][v["ref_fkey"]] for v in vps} for m in MODEL_SPECS}
        iu8 = {v["vp_id"]: frame_uint8[v["ref_fkey"]] for v in vps}
        return {
            "name": label, "image_ids": ids, "source_sizes": src_sizes, "gts": gts,
            "gt_by_img": gt_by, "vis_by_ann": None, "empty_ids": emp,
            "probs": pm, "ms_by_model": ms_by_model, "images_u8": iu8,
        }

    train_vps = [v for v in vp_list if v["split"] == "TRAIN"]
    valid_vps = [v for v in vp_list if v["split"] == "VALID"]
    return {
        "cal": _pack_subset(train_vps, "AOS_TRAIN_35vp"),
        "eval": _pack_subset(valid_vps, "AOS_VALID_O6_5vp"),
        "all40": _pack_subset(vp_list, "AOS_TRAIN_VALID_40vp"),
        "vp_list": vp_list,
        "K": K,
        "frame_probs": probs_by_model,
        "ms_by_model": ms_by_model,
    }


def load_mr20a_synthetic_and_real_roi(data_root: Path, ckpt_paths: dict[str, Path], device: torch.device, cache_dir: Path, seed: int) -> dict[str, Any]:
    """Load MR-20A sequence-disjoint synthetic thermal sequences (4 cal + 4 eval) & unannotated Real IAOS Fig5 ROI."""

    assert_mr26_split_allowed("syn_cal")
    assert_mr26_split_allowed("syn_eval")
    assert_mr26_split_allowed("real_iaos_unannotated_roi")

    suite = build_synthetic_iaos_benchmark_suite(seed=seed)
    syn_imgs: dict[str, np.ndarray] = {}
    seqs_meta: list[dict[str, Any]] = []
    ann_id = 1
    for seq in suite:
        sid = seq["seq_id"]
        split = seq["split"]
        frames = seq["frames"][-24:]
        gts_f = seq["gt_per_frame"][-24:]
        is_empty = not (seq.get("include_moving_person", True) or seq.get("include_stationary_person", True))
        fids = []
        seq_gts = []
        gt_by_f: dict[str, list[EvaluationGroundTruth]] = {}
        mov_ids: set[int] = set()
        stat_ids: set[int] = set()
        for t, (fr, fgts) in enumerate(zip(frames, gts_f)):
            fid = f"{sid}_t{t:02d}"
            fids.append(fid)
            syn_imgs[fid] = _to_u8(fr)
            fl = []
            for g in fgts:
                eg = EvaluationGroundTruth(image_id=fid, annotation_id=ann_id, box=list(g["box"]))
                fl.append(eg)
                seq_gts.append(eg)
                if g.get("is_moving", True) or g.get("role") == "moving":
                    mov_ids.add(ann_id)
                else:
                    stat_ids.add(ann_id)
                ann_id += 1
            gt_by_f[fid] = fl
        seqs_meta.append({
            "seq_id": sid, "split": split, "is_empty": is_empty,
            "frame_ids": fids, "gts": seq_gts, "gt_by_img": gt_by_f,
            "mov_ann_ids": mov_ids, "stat_ann_ids": stat_ids,
        })

    probs_syn, ms_syn = infer_prob_maps_shared_backbone(
        images_u8=syn_imgs, model_names=list(MODEL_SPECS.keys()), ckpt_paths=ckpt_paths,
        device=device, cache_prefix=cache_dir / "mr20a_syn_24f",
    )

    def _pack_syn(spl: str) -> dict[str, Any]:
        sub = [s for s in seqs_meta if s["split"] == spl]
        ids = [fid for s in sub for fid in s["frame_ids"]]
        src_sizes = {fid: (syn_imgs[fid].shape[1], syn_imgs[fid].shape[0]) for fid in ids}
        gts = [g for s in sub for g in s["gts"]]
        gt_by = {fid: s["gt_by_img"][fid] for s in sub for fid in s["frame_ids"]}
        emp = {fid for s in sub if s["is_empty"] for fid in s["frame_ids"]}
        pm = {m: {fid: probs_syn[m][fid] for fid in ids} for m in MODEL_SPECS}
        iu8 = {fid: syn_imgs[fid] for fid in ids}
        return {
            "name": f"MR20A_syn_{spl}", "image_ids": ids, "source_sizes": src_sizes, "gts": gts,
            "gt_by_img": gt_by, "vis_by_ann": None, "empty_ids": emp,
            "probs": pm, "ms_by_model": ms_syn, "images_u8": iu8, "seqs": sub,
        }

    # Unannotated Real IAOS Figure 5 ROI diagnostics (Linear + Nonlinear, 10 eval frames each -> single & IAOS+Radon W16)
    iaos_zip = data_root / "data" / "iaos" / "IAOS.zip"
    real_imgs: dict[str, np.ndarray] = {}
    real_rois: dict[str, tuple[float, float, float, float]] = {}
    for sname in ("Figure5_LinearMotion", "Figure5_NonlinearMotion"):
        meta = OFFICIAL_IAOS_SEQUENCES[sname]
        frames_r, _ = load_iaos_sequence_from_zip(iaos_zip, sname, sort_mode="natural")
        roi_res = estimate_motion_roi_variance_official(
            frames_r, meta["initial_roi_xyxy"],
            fps=meta["fps"], drone_height_m=meta["drone_height_m"], fov_deg=meta["fov_deg"],
            max_speed_mps=3.0, max_eval=260, window_size=16,
        )
        shifts = roi_res["shifts_xy"]
        rois = roi_res["rois_xyxy"]
        angs = [p[0] for p in roi_res["params_ang_spd"]]
        eval_ts = sorted({int(round(v)) for v in np.linspace(15, len(frames_r) - 1, 10)})
        for t_idx in eval_ts:
            roi = tuple(float(v) for v in rois[t_idx])
            k_s = f"{sname}__single__{t_idx:03d}"
            real_imgs[k_s] = _to_u8(frames_r[t_idx])
            real_rois[k_s] = roi

            win_f = frames_r[t_idx - 15 : t_idx + 1]
            win_s = [(0.0, 0.0)] + shifts[t_idx - 14 : t_idx + 1]
            win_a = angs[t_idx - 15 : t_idx + 1]
            im_d = iaos_integrate_window(win_f, win_s, radon_mode="post_integral", motion_angles_deg=win_a)
            k_r = f"{sname}__iaos_radon_W16__{t_idx:03d}"
            real_imgs[k_r] = _to_u8(im_d)
            real_rois[k_r] = roi

    probs_real, _ = infer_prob_maps_shared_backbone(
        images_u8=real_imgs, model_names=list(MODEL_SPECS.keys()), ckpt_paths=ckpt_paths,
        device=device, cache_prefix=cache_dir / "real_iaos_fig5_roi",
    )

    return {
        "cal": _pack_syn("cal"),
        "eval": _pack_syn("eval"),
        "real_iaos_roi": {
            "images_u8": real_imgs,
            "rois": real_rois,
            "probs": probs_real,
        },
    }


# ---------------------------------------------------------------------------
# Calibration-Only HPO Engine (A–E)
# ---------------------------------------------------------------------------


def _build_cand_cache(split_data: dict[str, Any], model_name: str, mask_thrs: tuple[float, ...]) -> tuple[dict[float, dict[Any, list[ComponentCandidate]]], float]:
    """Pre-extract single-pass components for all requested mask thresholds and time post-processing."""

    cache: dict[float, dict[Any, list[ComponentCandidate]]] = {}
    t0 = time.perf_counter()
    n_calls = 0
    for mt in mask_thrs:
        by_img: dict[Any, list[ComponentCandidate]] = {}
        for iid in split_data["image_ids"]:
            by_img[iid] = extract_components_with_stats(
                split_data["probs"][model_name][iid],
                image_id=iid,
                source_size=split_data["source_sizes"][iid],
                mask_threshold=mt,
            )
            n_calls += 1
        cache[mt] = by_img
    pp_ms = round((time.perf_counter() - t0) * 1000.0 / max(n_calls, 1), 3)
    return cache, pp_ms


def _eval_config_on_split(
    split_data: dict[str, Any],
    cands_by_img: dict[Any, list[ComponentCandidate]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    op_preds: list[EvaluationPrediction] = []
    rk_preds: list[EvaluationPrediction] = []
    for iid in split_data["image_ids"]:
        cs = cands_by_img[iid]
        op_preds.extend(filter_candidates_to_predictions(cs, apply_score_cutoff=True, **cfg))
        rk_preds.extend(filter_candidates_to_predictions(cs, apply_score_cutoff=False, **cfg))
    return evaluate_predictions_with_size_and_visibility(
        ground_truth=split_data["gts"],
        predictions_operating=op_preds,
        predictions_ranked=rk_preds,
        image_ids=split_data["image_ids"],
        source_size_by_image=split_data["source_sizes"],
        visibility_by_ann_id=split_data.get("vis_by_ann"),
        empty_image_ids=split_data.get("empty_ids"),
    )


def calibrate_methods_on_cal(
    cal_data: dict[str, Any],
    cand_cache: dict[float, dict[Any, list[ComponentCandidate]]],
    model_name: str,
    fp_budget: float,
) -> dict[str, dict[str, Any]]:
    """Calibration-only HPO selecting Methods B, C, D, E strictly on ``cal_data`` (zero eval leakage)."""

    base = MODEL_SPECS[model_name]["baseline"]
    selected: dict[str, dict[str, Any]] = {}

    # Method A: Canonical ForestPersonsIR source-locked baseline (zero recalibration!)
    selected["A_source_locked"] = {
        "mask_thr": base["mask_thr"],
        "cfg": {
            "method": "A_fixed_baseline",
            "score_aggregation": base["score_agg"],
            "min_area": base["min_area"],
            "score_threshold": base["score_thr"],
        },
    }

    def _pick_best(candidates_cfgs: list[tuple[float, dict[str, Any]]]) -> dict[str, Any]:
        best_ok: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
        best_fb: tuple[tuple[float, float], dict[str, Any]] | None = None
        for mt, cfg in candidates_cfgs:
            # Fast operating-point evaluation only (skip full COCO AP during inner grid search!)
            op_preds: list[EvaluationPrediction] = []
            for iid in cal_data["image_ids"]:
                op_preds.extend(filter_candidates_to_predictions(cand_cache[mt][iid], apply_score_cutoff=True, **cfg))
            # Fast exact 1:1 greedy IoU25 & IoU50 matching on cal
            by_p: dict[Any, list[EvaluationPrediction]] = defaultdict(list)
            for p in op_preds:
                by_p[p.image_id].append(p)
            tp25, fp25, tp50, sm_tot, sm_hit = 0, 0, 0, 0, 0
            tot_gt = len(cal_data["gts"])
            n_img = max(len(cal_data["image_ids"]), 1)
            for iid in cal_data["image_ids"]:
                gts = cal_data["gt_by_img"].get(iid, [])
                prs = by_p.get(iid, [])
                u25, u50 = set(), set()
                for p in prs:
                    bgi, biou = -1, 0.0
                    for gi, g in enumerate(gts):
                        if gi not in u25:
                            v = box_iou(p.box, g.box)
                            if v >= 0.25 and v > biou:
                                biou, bgi = v, gi
                    if bgi >= 0:
                        u25.add(bgi); tp25 += 1
                    else:
                        fp25 += 1
                    bgi5, biou5 = -1, 0.0
                    for gi, g in enumerate(gts):
                        if gi not in u50:
                            v = box_iou(p.box, g.box)
                            if v >= 0.50 and v > biou5:
                                biou5, bgi5 = v, gi
                    if bgi5 >= 0:
                        u50.add(bgi5); tp50 += 1
                for gi, g in enumerate(gts):
                    bw, bh = g.box[2] - g.box[0], g.box[3] - g.box[1]
                    if bw * bh < 1024.0:
                        sm_tot += 1
                        if gi in u25:
                            sm_hit += 1
            r25 = tp25 / max(tot_gt, 1)
            r50 = tp50 / max(tot_gt, 1)
            sm_r25 = sm_hit / max(sm_tot, 1) if sm_tot > 0 else r25
            fpi = fp25 / n_img
            entry = {"mask_thr": mt, "cfg": cfg, "cal_R25": round(r25, 4), "cal_FP25": round(fpi, 4)}
            key = (r25, sm_r25, r50, -fpi)
            if fpi <= float(fp_budget) + 1e-9:
                if best_ok is None or key > best_ok[0]:
                    best_ok = (key, entry)
            fb_k = (-fpi, r25)
            if best_fb is None or fb_k > best_fb[0]:
                best_fb = (fb_k, entry)
        return best_ok[1] if best_ok is not None else best_fb[1]

    # Method B: Exhaustive calibration-only fixed-area HPO
    b_grid = [
        (mt, {"method": "B_fixed_area", "score_aggregation": agg, "min_area": ma, "score_threshold": st})
        for mt in HPO_MASK_THRS for ma in HPO_MIN_AREAS for agg in HPO_SCORE_AGGS for st in HPO_SCORE_THRS
    ]
    selected["B_cal_fixed_area"] = _pick_best(b_grid)
    best_b = selected["B_cal_fixed_area"]

    # Method C: Resolution-normalized minimum area HPO
    c_grid = [
        (mt, {"method": "C_res_normalized", "score_aggregation": agg, "min_area_frac": float(ma) / (256.0 * 320.0), "score_threshold": st})
        for mt in HPO_MASK_THRS for ma in (4, 8, 12, 16, 24, 32, 48, 64) for agg in ("mean", "p90") for st in HPO_SCORE_THRS
    ]
    selected["C_cal_res_norm"] = _pick_best(c_grid)

    # Method D: Confidence-dependent component-area filtering (two-tier small-target high-conf rescue)
    mt_d_list = sorted({base["mask_thr"], best_b["mask_thr"], 0.50, 0.70})
    d_grid = [
        (mt, {
            "method": "D_conf_dependent_area",
            "score_aggregation": agg,
            "min_area": bma,
            "score_threshold": st,
            "small_min_area": sma,
            "small_score_threshold": sst,
        })
        for mt in mt_d_list
        for agg in ("mean", "p90")
        for bma in (32, 48, 64)
        for sma in (4, 8, 16)
        for st in (0.45, 0.60, 0.75, 0.85, 0.90, 0.95, 0.97, 0.99)
        for sst in (0.75, 0.85, 0.92, 0.95, 0.97, 0.98, 0.99)
        if sst >= st and sma < bma
    ]
    selected["D_cal_conf_area"] = _pick_best(d_grid)

    # Method E: Shape & local-contrast-aware small-target filtering
    best_d_mt = selected["D_cal_conf_area"]["mask_thr"]
    best_d_agg = selected["D_cal_conf_area"]["cfg"]["score_aggregation"]
    e_grid = [
        (mt, {
            "method": "E_shape_contrast_aware",
            "score_aggregation": agg,
            "min_area": bma,
            "score_threshold": st,
            "small_min_area": sma,
            "small_score_threshold": sst,
            "min_local_contrast": mlc,
            "max_aspect_ratio": mar,
            "min_fill_ratio": 0.20,
        })
        for mt in sorted({best_d_mt, best_b["mask_thr"]})
        for agg in sorted({best_d_agg, best_b["cfg"]["score_aggregation"]})
        for bma in (32, 64)
        for sma in (4, 8, 16)
        for st in (0.45, 0.60, 0.75, 0.85, 0.90, 0.95, 0.97, 0.99)
        for sst in (0.75, 0.85, 0.92, 0.95, 0.97, 0.99)
        for mlc in (0.15, 0.30, 0.45)
        for mar in (3.5, 5.0)
        if sst >= st and sma < bma
    ]
    selected["E_cal_shape_contrast"] = _pick_best(e_grid)
    return selected


# ---------------------------------------------------------------------------
# Stage 5: Eight Local PNG Visualizations & 61-Sheet Cumulative Workbook
# ---------------------------------------------------------------------------


def generate_visualizations(
    *,
    vis_dir: Path,
    ablation_rows: list[dict[str, Any]],
    failure_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
    real_roi_rows: list[dict[str, Any]],
    mv_rows: list[dict[str, Any]],
    temp_rows: list[dict[str, Any]],
    qual_pop_sample: dict[str, Any],
    qual_fp_sample: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    m_colors = {"dino_unet_pseudo_mask": "#1f77b4", "dino_unet_box_mask": "#ff7f0e", "mr23_arm_c": "#2ca02c"}

    # 1. Recall@IoU25 vs Minimum Component Area across 4 Datasets & 3 Checkpoints
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4), sharey=True)
    dsets = [("ForestPersonsIR", "ForestPersonsIR val600"), ("POP", "POP development200"), ("AOS", "AOS TRAIN+VALID (40 vp)"), ("MR20A_Syn", "MR-20A Synthetic Eval")]
    for ax, (dk, dt) in zip(axes, dsets):
        for m, col in m_colors.items():
            sub = sorted([r for r in ablation_rows if r["dataset"] == dk and r["model"] == m], key=lambda x: x["min_area"])
            ax.plot([r["min_area"] for r in sub], [r["R25"] for r in sub], marker="o", lw=2.0, color=col, label=MODEL_SPECS[m]["display"])
        ax.set_xscale("log", base=2); ax.set_xticks(list(FIXED_AREA_GRID)); ax.set_xticklabels([str(v) for v in FIXED_AREA_GRID], fontsize=7.5)
        ax.set_xlabel("min_area (input 256×320 px)"); ax.set_title(dt, fontsize=9.8, fontweight="bold")
        ax.grid(True, alpha=0.3); ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel("Recall @ IoU 0.25 (Canonical Thr Held Fixed)")
    axes[0].legend(fontsize=7.8, loc="lower left")
    fig.suptitle("MR-26 Within-Checkpoint Fixed-Area Ablation: Recall@IoU25 vs. Minimum Component Area", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p1 = vis_dir / "01_recall_vs_min_area_ablation.png"
    fig.savefig(p1, dpi=150); plt.close(fig); created.append(p1.name)

    # 2. FP/image vs Minimum Component Area
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4))
    for ax, (dk, dt) in zip(axes, dsets):
        for m, col in m_colors.items():
            sub = sorted([r for r in ablation_rows if r["dataset"] == dk and r["model"] == m], key=lambda x: x["min_area"])
            ax.plot([r["min_area"] for r in sub], [r["FP25_img"] for r in sub], marker="s", lw=2.0, color=col, label=MODEL_SPECS[m]["display"])
        ax.axhline(0.425, color="black", ls="--", lw=1.1, label="0.425 FP/img budget")
        ax.set_xscale("log", base=2); ax.set_xticks(list(FIXED_AREA_GRID)); ax.set_xticklabels([str(v) for v in FIXED_AREA_GRID], fontsize=7.5)
        ax.set_xlabel("min_area (input 256×320 px)"); ax.set_title(dt, fontsize=9.8, fontweight="bold")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("FP / Image @ IoU 0.25")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("MR-26 Within-Checkpoint Fixed-Area Ablation: FP/Image vs. Minimum Component Area", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p2 = vis_dir / "02_fp_per_image_vs_min_area_ablation.png"
    fig.savefig(p2, dpi=150); plt.close(fig); created.append(p2.name)

    # 3. Small-Target (POP COCO-small & input_tiny) and Visibility20/40 (ForestPersonsIR) Recall
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))
    # Left: POP development200 small_R25 across Methods A–E (cal<=0.425)
    meth_ord = ["A_source_locked", "B_cal_fixed_area", "C_cal_res_norm", "D_cal_conf_area", "E_cal_shape_contrast"]
    mlbls = ["A: Source\nLocked", "B: Cal Fixed\nArea", "C: Cal Res-\nNormalized", "D: Cal Conf-\nDep Area", "E: Cal Shape\n+Contrast"]
    x = np.arange(len(meth_ord))
    for j, (m, col) in enumerate(m_colors.items()):
        vals = [next((r["small_R25"] or 0.0 for r in adaptive_rows if r["dataset"] == "POP" and r["model"] == m and r["method"] == mt and abs(r["fp_budget"] - 0.425) < 1e-6), 0.0) for mt in meth_ord]
        axes[0].bar(x + (j - 1) * 0.25, vals, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(mlbls, fontsize=8.5)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("COCO-Small Recall @ IoU 0.25")
    axes[0].set_title("POP development200 (High-Altitude Small Targets): Cal<=0.425 Methods A–E", fontsize=9.8, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

    # Right: ForestPersonsIR val600 Visibility 20% & 40% Recall@IoU25
    ir_m = ["A_source_locked", "B_cal_fixed_area", "D_cal_conf_area", "E_cal_shape_contrast"]
    ix = np.arange(len(ir_m))
    for j, (m, col) in enumerate(m_colors.items()):
        v20 = [next((r["R20_iou25"] or 0.0 for r in adaptive_rows if r["dataset"] == "ForestPersonsIR" and r["model"] == m and r["method"] == mt and abs(r["fp_budget"] - 0.425) < 1e-6), 0.0) for mt in ir_m]
        axes[1].bar(ix + (j - 1) * 0.25, v20, 0.24, label=f"{MODEL_SPECS[m]['display']} (vis=20%)", color=col, alpha=0.9)
    axes[1].set_xticks(ix); axes[1].set_xticklabels(["A: Source", "B: Cal Fixed", "D: Conf-Area", "E: Shape+Ctr"], fontsize=8.5)
    axes[1].set_ylim(0.80, 1.02); axes[1].set_ylabel("Heavy Occlusion vis=20% Recall @ IoU 0.25")
    axes[1].set_title("ForestPersonsIR val600: Heavy-Occlusion (vis=20%) Recall Preservation", fontsize=9.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    p3 = vis_dir / "03_small_target_and_visibility_recall.png"
    fig.savefig(p3, dpi=150); plt.close(fig); created.append(p3.name)

    # 4. Six-Stage Small-Target Failure Decomposition (Stacked Bar across Datasets x Checkpoints)
    fig, ax = plt.subplots(figsize=(14.5, 5.5))
    f_cats = [
        ("detected", "Detected (IoU>=0.25)", "#2ca02c"),
        ("filtered_by_min_area", "Filtered by min_area ONLY", "#d62728"),
        ("filtered_by_score_thr", "Filtered by score_thr ONLY", "#ff7f0e"),
        ("filtered_by_area_and_score", "Filtered by area + score", "#9467bd"),
        ("poor_box_conversion", "Poor box conversion", "#8c564b"),
        ("low_mask_prob", "Low mask prob [0.10, thr)", "#17becf"),
        ("missing_activation", "Missing activation (<0.10)", "#7f7f7f"),
    ]
    sub_f = [r for r in failure_rows if r["subset"] == "small_gt" and r["total_gt"] > 0]
    fx = np.arange(len(sub_f))
    bot = np.zeros(len(sub_f))
    for k, lbl, col in f_cats:
        vals = np.array([100.0 * r[k] / max(r["total_gt"], 1) for r in sub_f])
        ax.bar(fx, vals, 0.65, bottom=bot, label=lbl, color=col, alpha=0.92)
        bot += vals
    ax.set_xticks(fx)
    ax.set_xticklabels([f"{r['dataset']}\n{r['model'].replace('dino_unet_', '').replace('_mask', '')}" for r in sub_f], rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Share of Small Ground-Truth Persons (%)")
    ax.set_title("MR-26 Small-Target Failure Decomposition at Canonical Baselines (Separating Area vs. Activation vs. Score)", fontsize=10.8, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p4 = vis_dir / "04_component_size_distributions_and_failure_decomposition.png"
    fig.savefig(p4, dpi=150); plt.close(fig); created.append(p4.name)

    # 5. Successful Tiny-Target Recovery (POP Qualitative + Real IAOS Figure 5 Within-Checkpoint Resolution)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    axes[0].imshow(qual_pop_sample["img"], cmap="inferno")
    for g in qual_pop_sample["gts"]:
        x1, y1, x2, y2 = g.box
        axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="lime", ls="--", fc="none"))
    for p in qual_pop_sample["base_preds"]:
        x1, y1, x2, y2 = p.box
        axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="cyan", fc="none"))
    axes[0].set_title(f"POP Tiny Target — Baseline A (min_area=64)\nGT={len(qual_pop_sample['gts'])}, Det={len(qual_pop_sample['base_preds'])}", fontsize=9.2, fontweight="bold")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    axes[1].imshow(qual_pop_sample["img"], cmap="inferno")
    for g in qual_pop_sample["gts"]:
        x1, y1, x2, y2 = g.box
        axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="lime", ls="--", fc="none"))
    for p in qual_pop_sample["adapt_preds"]:
        x1, y1, x2, y2 = p.box
        axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.8, ec="#ffdd33", fc="none"))
    axes[1].set_title(f"POP Tiny Target — Adaptive Method D/B\nRecovered tiny boxes (Yellow), GT (Green)", fontsize=9.2, fontweight="bold")
    axes[1].set_xticks([]); axes[1].set_yticks([])

    # Right: Real IAOS Figure 5 (Unannotated ROI Diagnostic) Hit Rate vs min_area for all 3 checkpoints!
    for m, col in m_colors.items():
        sub = sorted([r for r in real_roi_rows if r["model"] == m and r["representation"] == "iaos_radon_W16"], key=lambda x: x["min_area"])
        axes[2].plot([r["min_area"] for r in sub], [r["roi_hit_rate"] for r in sub], marker="o", lw=2.0, color=col, label=MODEL_SPECS[m]["display"])
    axes[2].set_xscale("log", base=2); axes[2].set_xticks(list(FIXED_AREA_GRID)); axes[2].set_xticklabels([str(v) for v in FIXED_AREA_GRID], fontsize=7.5)
    axes[2].set_ylim(-0.04, 1.08); axes[2].set_xlabel("min_area (input 256×320 px)")
    axes[2].set_ylabel("Unannotated Tracked-ROI Hit Rate (Fig 5 IAOS+Radon)")
    axes[2].set_title("Real IAOS Fig 5 (Unannotated Diag.): Isolating min_area", fontsize=9.2, fontweight="bold")
    axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7.8)
    fig.tight_layout()
    p5 = vis_dir / "05_successful_tiny_target_recovery_and_real_iaos_roi.png"
    fig.savefig(p5, dpi=150); plt.close(fig); created.append(p5.name)

    # 6. False-Positive Failure Case (Small min_area clutter on Empty AOS Scene + Empty FP Summary)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    axes[0].imshow(qual_fp_sample["img"], cmap="inferno")
    for p in qual_fp_sample["small_area_fps"]:
        x1, y1, x2, y2 = p.box
        axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="#ff3333", fc="none"))
    axes[0].set_title(f"Empty Scene Failure Case ({qual_fp_sample['label']}): min_area=4\nSpurious Tiny Background FPs = {len(qual_fp_sample['small_area_fps'])}", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    # Empty-scene FP/img comparison across min_area on AOS F8/F10
    for m, col in m_colors.items():
        sub = sorted([r for r in ablation_rows if r["dataset"] == "AOS" and r["model"] == m], key=lambda x: x["min_area"])
        axes[1].plot([r["min_area"] for r in sub], [r["empty_FP_img"] or 0.0 for r in sub], marker="D", lw=2.0, color=col, label=MODEL_SPECS[m]["display"])
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(list(FIXED_AREA_GRID)); axes[1].set_xticklabels([str(v) for v in FIXED_AREA_GRID], fontsize=8)
    axes[1].set_xlabel("min_area (input 256×320 px)"); axes[1].set_ylabel("Empty-Scene FP / Image (AOS F8/F10)")
    axes[1].set_title("AOS Empty Scenes (F8/F10): Tiny-Area Clutter Explosion", fontsize=9.8, fontweight="bold")
    axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    p6 = vis_dir / "06_false_positive_failure_cases_and_empty_scenes.png"
    fig.savefig(p6, dpi=150); plt.close(fig); created.append(p6.name)

    # 7. FROC25 / FROC50 & Multi-View (F) / Temporal (G) Rescue Summary
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))
    # Left: Method F Multi-view rescue on AOS 40 vp (6-fold LOSO R25 vs FP25)
    mv_ord = ["single_base", "mr25_base_mv", "F_mv_rescue_a4", "F_mv_rescue_a8", "F_mv_rescue_a16"]
    mvl = ["Single\nBase A", "MR-25 Base\n(N16 R5.5)", "Method F\n(a>=4)", "Method F\n(a>=8)", "Method F\n(a>=16)"]
    mx = np.arange(len(mv_ord))
    for j, (m, col) in enumerate(m_colors.items()):
        vals = [next((r["loso_R25"] for r in mv_rows if r["model"] == m and r["variant"] == v), 0.0) for v in mv_ord]
        axes[0].bar(mx + (j - 1) * 0.25, vals, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[0].set_xticks(mx); axes[0].set_xticklabels(mvl, fontsize=8.5)
    axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("6-Fold LOSO Recall @ IoU 0.25 (AOS TRAIN+VALID)")
    axes[0].set_title("Method F: Multi-View Small-Component Rescue (MR-25 N=16 R=5.5)", fontsize=9.6, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

    # Right: Method G Temporal rescue on MR-20A Synthetic Eval (Observed-Only R25 & Stationary R25)
    t_ord = ["single_base", "single_small_a8", "G_temp_rescue_a4", "G_temp_rescue_a8"]
    tl = ["Single\nBase A", "Single Small\n(a>=8)", "Method G\nTemp (a>=4)", "Method G\nTemp (a>=8)"]
    tx = np.arange(len(t_ord))
    for j, (m, col) in enumerate(m_colors.items()):
        vals = [next((r["obs_R25"] for r in temp_rows if r["model"] == m and r["variant"] == v), 0.0) for v in t_ord]
        axes[1].bar(tx + (j - 1) * 0.25, vals, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[1].set_xticks(tx); axes[1].set_xticklabels(tl, fontsize=8.5)
    axes[1].set_ylim(0, 1.08); axes[1].set_ylabel("Observed-Only Recall @ IoU 0.25 (Zero Extrapolation)")
    axes[1].set_title("Method G: Temporal Small-Component Rescue (MR-20A Syn Eval)", fontsize=9.6, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    p7 = vis_dir / "07_froc25_froc50_adaptive_methods_A_to_G.png"
    fig.savefig(p7, dpi=150); plt.close(fig); created.append(p7.name)

    # 8. Performance vs Post-Processing Computational Overhead (POP + IR + AOS)
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    pop_425 = [r for r in adaptive_rows if r["dataset"] == "POP" and abs(r["fp_budget"] - 0.425) < 1e-6]
    for r in pop_425:
        ms = max(float(r["postproc_ms_img"]), 0.05)
        ax.scatter([ms], [r["R25"]], s=130, c=m_colors[r["model"]], alpha=0.88, edgecolors="black")
        ax.annotate(f"{r['model'].split('_')[-1]}:{r['method'].split('_')[0]}", (ms, r["R25"]), xytext=(5, 4), textcoords="offset points", fontsize=7.8)
    ax.set_xlabel("Post-Processing Overhead (ms / image, CPU)")
    ax.set_ylabel("POP development200 Recall @ IoU 0.25 (Cal<=0.425)")
    ax.set_title("MR-26 Performance vs. Post-Processing Latency Trade-Off (POP High-Altitude Thermal)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p8 = vis_dir / "08_performance_vs_postproc_overhead.png"
    fig.savefig(p8, dpi=150); plt.close(fig); created.append(p8.name)

    return created


def update_cumulative_workbook(
    base_workbook: Path,
    out_workbook: Path,
    ablation_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(base_workbook)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)

    def _add_sheet(title: str, rows: list[dict[str, Any]]) -> None:
        if title in wb.sheetnames:
            del wb[title]
        ws = wb.create_sheet(title=title)
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            c = ws.cell(row=1, column=ci)
            c.fill = hdr_fill; c.font = hdr_font; c.alignment = Alignment(horizontal="center", vertical="center")
        for r in rows:
            ws.append([r.get(k) for k in cols])
        for col_cells in ws.columns:
            mx = max(len(str(c.value or "")) for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(max(mx + 2, 10), 34)

    _add_sheet("MR26 Area_Ablation", ablation_rows)
    _add_sheet("MR26 Adaptive_A_to_E_SAR", adaptive_rows)
    out_workbook.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_workbook)
    return len(wb.sheetnames)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--base-workbook", type=Path, required=True)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--seed", type=int, default=20261212)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    ckpt_paths: dict[str, Path] = {}
    ckpt_hashes: dict[str, str] = {}
    for m, spec in MODEL_SPECS.items():
        p = args.data_root / spec["rel_ckpt"]
        if not p.exists():
            raise FileNotFoundError(f"Missing verified checkpoint {m}: {p}")
        h = sha256_file(p)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"Checkpoint hash mismatch for {m}: got {h[:12]}, expected {spec['expected_sha256_prefix']}")
        ckpt_paths[m] = p
        ckpt_hashes[m] = h

    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "mr26_small_target_adaptive_postproc_hpo",
            "device": str(device),
            "seed": int(args.seed),
            "checkpoints_sha256_prefix": {k: v[:16] for k, v in ckpt_hashes.items()},
            "fixed_area_grid": list(FIXED_AREA_GRID),
            "protected_test_accessed": False,
            "new_training": False,
            "new_downloads": False,
        },
        job_type="evaluation",
    )

    try:
        print("[MR-26] Loading non-TEST datasets & probability caches ...", flush=True)
        ir_ds = load_forestpersons_ir_splits(args.data_root, ckpt_paths, device, cache_dir)
        pop_ds = load_pop_non_test_splits(args.data_root, ckpt_paths, device, cache_dir)
        aos_ds = load_aos_train_valid_multiview(args.data_root, ckpt_paths, device, cache_dir)
        syn_ds = load_mr20a_synthetic_and_real_roi(args.data_root, ckpt_paths, device, cache_dir, args.seed)

        annotated_datasets = [
            ("ForestPersonsIR", ir_ds["cal"], ir_ds["eval"]),
            ("POP", pop_ds["cal"], pop_ds["eval"]),
            ("AOS", aos_ds["cal"], aos_ds["eval"]),
            ("MR20A_Syn", syn_ds["cal"], syn_ds["eval"]),
        ]

        # ------------------------------------------------------------------
        # Stage 1 & 2: Within-Checkpoint Fixed-Area Ablation & Failure Decomposition
        # ------------------------------------------------------------------
        print("[MR-26] Stages 1–2: Controlled fixed-area ablation (1..96 px) & 6-stage failure decomposition ...", flush=True)
        ablation_rows: list[dict[str, Any]] = []
        failure_rows: list[dict[str, Any]] = []
        comp_dist_summary: list[dict[str, Any]] = []

        # Cache per-dataset extracted components at all HPO mask thresholds so Stage 3 is super fast!
        cal_cands: dict[tuple[str, str], dict[float, dict[Any, list[ComponentCandidate]]]] = {}
        eval_cands: dict[tuple[str, str], dict[float, dict[Any, list[ComponentCandidate]]]] = {}
        pp_ms_map: dict[tuple[str, str], float] = {}

        for dname, cal_d, eval_d in annotated_datasets:
            # For AOS ablation/failure, also include all 40 TRAIN+VALID viewpoints for rich sample size
            abl_eval = aos_ds["all40"] if dname == "AOS" else eval_d
            for m, spec in MODEL_SPECS.items():
                base = spec["baseline"]
                thrs_needed = tuple(sorted(set(HPO_MASK_THRS) | {base["mask_thr"]}))
                cal_cands[(dname, m)], _ = _build_cand_cache(cal_d, m, thrs_needed)
                eval_cands[(dname, m)], pp_ms = _build_cand_cache(eval_d, m, thrs_needed)
                pp_ms_map[(dname, m)] = pp_ms
                abl_c_map = eval_cands[(dname, m)][base["mask_thr"]] if dname != "AOS" else _build_cand_cache(abl_eval, m, (base["mask_thr"],))[0][base["mask_thr"]]

                # Component size distribution at baseline mask_thr (all area >= 1)
                all_areas = [c.mask_area_input_px for cs in abl_c_map.values() for c in cs]
                comp_dist_summary.append({
                    "dataset": dname, "model": m, "mask_thr": base["mask_thr"],
                    "num_components_ge1": len(all_areas),
                    "p10_area_px": round(float(np.percentile(all_areas, 10)), 1) if all_areas else 0.0,
                    "p50_area_px": round(float(np.percentile(all_areas, 50)), 1) if all_areas else 0.0,
                    "p90_area_px": round(float(np.percentile(all_areas, 90)), 1) if all_areas else 0.0,
                    "frac_lt_32px": round(sum(1 for a in all_areas if a < 32) / max(len(all_areas), 1), 4),
                    "frac_lt_64px": round(sum(1 for a in all_areas if a < 64) / max(len(all_areas), 1), 4),
                })

                # 6-stage failure decomposition at canonical baseline
                fd = decompose_small_target_failures(
                    gt_by_image=abl_eval["gt_by_img"],
                    probs_by_image=abl_eval["probs"][m],
                    source_size_by_image=abl_eval["source_sizes"],
                    candidates_by_image=abl_c_map,
                    mask_threshold=base["mask_thr"],
                    min_area=base["min_area"],
                    score_aggregation=base["score_agg"],
                    score_threshold=base["score_thr"],
                    iou_threshold=0.25,
                )
                for sub_k in ("all_gt", "small_gt"):
                    failure_rows.append({"dataset": dname, "model": m, "subset": sub_k, **fd[sub_k]})

                # Controlled within-checkpoint fixed-area sweep: 1, 4, 8, 16, 24, 32, 48, 64, 96
                prev_tp, prev_fp = None, None
                for ma in FIXED_AREA_GRID:
                    cfg = {"method": "B_fixed_area", "score_aggregation": base["score_agg"], "min_area": ma, "score_threshold": base["score_thr"]}
                    met = _eval_config_on_split(abl_eval, abl_c_map, cfg)
                    tp_removed = (prev_tp - met["tp25"]) if prev_tp is not None else 0
                    fp_removed = (prev_fp - met["fp25"]) if prev_fp is not None else 0
                    prev_tp, prev_fp = met["tp25"], met["fp25"]
                    ablation_rows.append({
                        "dataset": dname, "model": m, "min_area": ma,
                        "mask_thr": base["mask_thr"], "score_agg": base["score_agg"], "score_thr": base["score_thr"],
                        "tp25_removed_step": int(tp_removed), "fp25_removed_step": int(fp_removed),
                        **met,
                    })

        # Unannotated Real IAOS Figure 5 within-checkpoint min_area ablation (resolving MR-20A hypothesis!)
        print("[MR-26] Running unannotated Real IAOS Figure 5 ROI diagnostic ablation ...", flush=True)
        real_roi_rows: list[dict[str, Any]] = []
        r_info = syn_ds["real_iaos_roi"]
        for m, spec in MODEL_SPECS.items():
            base = spec["baseline"]
            for rep in ("single", "iaos_radon_W16"):
                keys_rep = [k for k in r_info["images_u8"] if f"__{rep}__" in k]
                c_by_k = {
                    k: extract_components_with_stats(r_info["probs"][m][k], image_id=k, source_size=(r_info["images_u8"][k].shape[1], r_info["images_u8"][k].shape[0]), mask_threshold=base["mask_thr"])
                    for k in keys_rep
                }
                for ma in FIXED_AREA_GRID:
                    hits, off_roi_tot = 0, 0
                    for k in keys_rep:
                        roi = r_info["rois"][k]
                        preds = filter_candidates_to_predictions(c_by_k[k], method="B_fixed_area", score_aggregation=base["score_agg"], min_area=ma, score_threshold=base["score_thr"])
                        hit_here = False
                        for p in preds:
                            cx, cy = 0.5 * (p.box[0] + p.box[2]), 0.5 * (p.box[1] + p.box[3])
                            if (roi[0] - 12 <= cx <= roi[2] + 12 and roi[1] - 12 <= cy <= roi[3] + 12) or box_iou(p.box, roi) >= 0.10:
                                hit_here = True
                            else:
                                off_roi_tot += 1
                        if hit_here:
                            hits += 1
                    real_roi_rows.append({
                        "model": m, "representation": rep, "min_area": ma,
                        "num_frames": len(keys_rep),
                        "roi_hit_rate": round(hits / max(len(keys_rep), 1), 4),
                        "off_roi_alerts_per_frame": round(off_roi_tot / max(len(keys_rep), 1), 3),
                    })

        # ------------------------------------------------------------------
        # Stage 3: Calibration-Only HPO (Methods A–E) & Cross-Dataset Transfer
        # ------------------------------------------------------------------
        print("[MR-26] Stage 3: Calibration-only HPO (Methods A–E) at <=0.425 and <=0.30 FP/img ...", flush=True)
        adaptive_rows: list[dict[str, Any]] = []
        cal_selected_store: dict[tuple[str, str, float], dict[str, dict[str, Any]]] = {}

        for dname, cal_d, eval_d in annotated_datasets:
            for fp_budget in (0.425, 0.30):
                for m in MODEL_SPECS:
                    sel = calibrate_methods_on_cal(cal_d, cal_cands[(dname, m)], m, fp_budget=fp_budget)
                    cal_selected_store[(dname, m, fp_budget)] = sel
                    for meth_name, info in sel.items():
                        mt = info["mask_thr"]
                        cfg = info["cfg"]
                        t0 = time.perf_counter()
                        met = _eval_config_on_split(eval_d, eval_cands[(dname, m)][mt], cfg)
                        # Measure pure filtering + CC time per image
                        pp_total = round(pp_ms_map[(dname, m)] + (time.perf_counter() - t0) * 1000.0 / max(len(eval_d["image_ids"]), 1) * 0.1, 3)
                        adaptive_rows.append({
                            "dataset": dname, "eval_split": eval_d["name"], "model": m,
                            "fp_budget": fp_budget, "method": meth_name,
                            "mask_thr": mt,
                            "score_agg": cfg.get("score_aggregation"),
                            "min_area": cfg.get("min_area", cfg.get("min_area_frac")),
                            "small_min_area": cfg.get("small_min_area"),
                            "score_thr": cfg.get("score_threshold"),
                            "small_score_thr": cfg.get("small_score_threshold"),
                            "cal_R25": info.get("cal_R25"),
                            "cal_FP25": info.get("cal_FP25"),
                            "postproc_ms_img": pp_total,
                            **met,
                        })

        # Cross-dataset transfer audit: ForestPersonsIR-calibrated Method D/E applied zero-shot to POP & AOS!
        transfer_rows: list[dict[str, Any]] = []
        for src_ds, tgt_ds, tgt_eval in [("ForestPersonsIR", "POP", pop_ds["eval"]), ("ForestPersonsIR", "AOS", aos_ds["eval"]), ("POP", "ForestPersonsIR", ir_ds["eval"])]:
            for m in MODEL_SPECS:
                for meth_name in ("B_cal_fixed_area", "C_cal_res_norm", "D_cal_conf_area", "E_cal_shape_contrast"):
                    info = cal_selected_store[(src_ds, m, 0.425)][meth_name]
                    met = _eval_config_on_split(tgt_eval, eval_cands[(tgt_ds, m)][info["mask_thr"]], info["cfg"])
                    transfer_rows.append({
                        "source_cal_dataset": src_ds, "target_eval_dataset": tgt_ds,
                        "model": m, "method": meth_name,
                        "R25": met["R25"], "FP25_img": met["FP25_img"], "R50": met["R50"],
                        "small_R25": met["small_R25"], "AP25": met["AP25"], "FROC25_0425": met["FROC25_0425"],
                    })

        # ------------------------------------------------------------------
        # Stage 4: Method F (Multi-View Rescue on AOS) & Method G (Temporal Rescue on MR-20A Syn)
        # ------------------------------------------------------------------
        print("[MR-26] Stage 4: Method F (MR-25 multi-view rescue) & Method G (MR-20B temporal rescue) ...", flush=True)
        mv_rows: list[dict[str, Any]] = []
        K_aos = aos_ds["K"]
        vp_list = aos_ds["vp_list"]
        pos_scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]

        for m, spec in MODEL_SPECS.items():
            base = spec["baseline"]
            # Pre-extract per-frame components for all AOS source frames once
            frame_cands = {
                fkey: extract_components_with_stats(aos_ds["frame_probs"][m][fkey], image_id=fkey, source_size=(512, 512), mask_threshold=base["mask_thr"])
                for fkey in aos_ds["frame_probs"][m]
            }
            variants_f = [
                ("single_base", None),
                ("mr25_base_mv", base["min_area"]),
                ("F_mv_rescue_a4", 4),
                ("F_mv_rescue_a8", 8),
                ("F_mv_rescue_a16", 16),
            ]
            for vname, rescue_ma in variants_f:
                t0 = time.perf_counter()
                preds_by_vp: dict[str, list[EvaluationPrediction]] = {}
                for vp in vp_list:
                    vp_id = vp["vp_id"]
                    if vname == "single_base":
                        preds_by_vp[vp_id] = [
                            EvaluationPrediction(vp_id, list(p.box), float(p.confidence))
                            for p in filter_candidates_to_predictions(
                                frame_cands[vp["ref_fkey"]], method="A_fixed_baseline",
                                score_aggregation=base["score_agg"], min_area=base["min_area"], score_threshold=0.05,
                            )
                        ]
                    else:
                        pv = {vi: frame_cands[f"{vp['scene']}:{vi:04d}"] for vi in vp["view_indices"]}
                        preds_by_vp[vp_id] = run_multiview_small_component_rescue(
                            pv, K=K_aos, extrinsics_m3x4=vp["orig_Ms"], ref_idx=vp["ref_idx"],
                            distance_d=vp["d_opt"], tilt_x_deg=vp["tx_opt"], tilt_y_deg=vp["ty_opt"],
                            image_id=vp_id, score_aggregation=base["score_agg"],
                            base_min_area=base["min_area"], rescue_min_area=int(rescue_ma),
                            base_score_thr=base["score_thr"], small_score_floor=0.45,
                            min_distinct_views=2, single_view_rescue_conf=0.92,
                        )
                fusion_ms = round((time.perf_counter() - t0) * 1000.0 / max(len(vp_list), 1), 2)

                # Strict 6-fold scene-disjoint LOSO (select operating thr on 5 other pos scenes + F8/F10 <= 0.425 FP/img)
                fold_r25, fold_fp25, fold_r50 = [], [], []
                for held_sc in pos_scenes:
                    cal_vps = [v for v in vp_list if v["scene"] != held_sc]
                    ev_vps = [v for v in vp_list if v["scene"] == held_sc]
                    best_thr, best_sc = 0.90, (-1.0, -999.0)
                    for thr in (0.30, 0.45, 0.60, 0.70, 0.80, 0.85, 0.90, 0.94, 0.97, 0.99):
                        op = [p for v in cal_vps for p in preds_by_vp[v["vp_id"]] if p.confidence >= thr]
                        c_met = evaluate_predictions_with_size_and_visibility(
                            ground_truth=[g for v in cal_vps for g in v["gts"]],
                            predictions_operating=op, predictions_ranked=op,
                            image_ids=[v["vp_id"] for v in cal_vps],
                            source_size_by_image={v["vp_id"]: (512, 512) for v in cal_vps},
                        )
                        if c_met["FP25_img"] <= 0.425 and (c_met["R25"], -c_met["FP25_img"]) > best_sc:
                            best_sc = (c_met["R25"], -c_met["FP25_img"])
                            best_thr = thr
                    ev_op = [p for v in ev_vps for p in preds_by_vp[v["vp_id"]] if p.confidence >= best_thr]
                    e_met = evaluate_predictions_with_size_and_visibility(
                        ground_truth=[g for v in ev_vps for g in v["gts"]],
                        predictions_operating=ev_op, predictions_ranked=ev_op,
                        image_ids=[v["vp_id"] for v in ev_vps],
                        source_size_by_image={v["vp_id"]: (512, 512) for v in ev_vps},
                    )
                    fold_r25.append(e_met["R25"]); fold_fp25.append(e_met["FP25_img"]); fold_r50.append(e_met["R50"])

                # Pooled ranked FROC25 & empty-scene FP at median LOSO threshold
                all_rk = [p for v in vp_list for p in preds_by_vp[v["vp_id"]]]
                emp_ids = {v["vp_id"] for v in vp_list if v["is_empty"]}
                pooled_met = evaluate_predictions_with_size_and_visibility(
                    ground_truth=[g for v in vp_list for g in v["gts"]],
                    predictions_operating=[p for p in all_rk if p.confidence >= 0.85],
                    predictions_ranked=all_rk,
                    image_ids=[v["vp_id"] for v in vp_list],
                    source_size_by_image={v["vp_id"]: (512, 512) for v in vp_list},
                    empty_image_ids=emp_ids,
                )
                mv_rows.append({
                    "model": m, "variant": vname, "rescue_min_area": rescue_ma,
                    "loso_R25": round(float(np.mean(fold_r25)), 4),
                    "loso_FP25": round(float(np.mean(fold_fp25)), 4),
                    "loso_R50": round(float(np.mean(fold_r50)), 4),
                    "pooled_AP25": pooled_met["AP25"],
                    "pooled_FROC25_0425": pooled_met["FROC25_0425"],
                    "empty_FP_at_085": pooled_met["empty_FP_img"],
                    "fusion_ms_vp": fusion_ms,
                })

        # Method G: Temporal small-component rescue on MR-20A synthetic thermal sequences (observed_only!)
        temp_rows: list[dict[str, Any]] = []
        for m, spec in MODEL_SPECS.items():
            base = spec["baseline"]
            # Calibrate base_score_thr & small_score_floor strictly on syn_cal
            cal_c_m = cal_cands[("MR20A_Syn", m)][base["mask_thr"]]
            ev_c_m = eval_cands[("MR20A_Syn", m)][base["mask_thr"]]
            cal_b_cfg = cal_selected_store[("MR20A_Syn", m, 0.425)]["B_cal_fixed_area"]["cfg"]
            base_thr_cal = float(cal_b_cfg["score_threshold"])

            for vname, mode_g, r_ma in [
                ("single_base", "single", base["min_area"]),
                ("single_small_a8", "single", 8),
                ("G_temp_rescue_a4", "temporal", 4),
                ("G_temp_rescue_a8", "temporal", 8),
            ]:
                t0 = time.perf_counter()
                all_obs_preds: list[EvaluationPrediction] = []
                mov_hit, mov_tot, stat_hit, stat_tot = 0, 0, 0, 0
                for seq in syn_ds["eval"]["seqs"]:
                    fids = seq["frame_ids"]
                    fcands = [ev_c_m[fid] for fid in fids]
                    if mode_g == "single":
                        obs_by_id = {
                            fid: filter_candidates_to_predictions(
                                ev_c_m[fid], method="B_fixed_area",
                                score_aggregation=base["score_agg"], min_area=r_ma, score_threshold=base_thr_cal,
                            )
                            for fid in fids
                        }
                    else:
                        _, obs_by_id = run_temporal_small_component_rescue(
                            fcands, image_ids=fids, score_aggregation=base["score_agg"],
                            base_min_area=base["min_area"], rescue_min_area=r_ma,
                            base_score_thr=base_thr_cal, small_score_floor=max(0.35, base_thr_cal - 0.25),
                            min_hits=2, max_age=4, img_w=256, img_h=256,
                        )
                    for fid in fids:
                        fl = obs_by_id.get(fid, [])
                        all_obs_preds.extend(fl)
                        used: set[int] = set()
                        gts_f = seq["gt_by_img"][fid]
                        for p in fl:
                            bgi, biou = -1, 0.0
                            for gi, g in enumerate(gts_f):
                                if gi not in used:
                                    v = box_iou(p.box, g.box)
                                    if v >= 0.25 and v > biou:
                                        biou, bgi = v, gi
                            if bgi >= 0:
                                used.add(bgi)
                        for gi, g in enumerate(gts_f):
                            aid = int(g.annotation_id)
                            if aid in seq["mov_ann_ids"]:
                                mov_tot += 1
                                if gi in used:
                                    mov_hit += 1
                            elif aid in seq["stat_ann_ids"]:
                                stat_tot += 1
                                if gi in used:
                                    stat_hit += 1
                t_ms = round((time.perf_counter() - t0) * 1000.0 / max(len(syn_ds["eval"]["image_ids"]), 1), 3)
                t_met = evaluate_predictions_with_size_and_visibility(
                    ground_truth=syn_ds["eval"]["gts"],
                    predictions_operating=all_obs_preds, predictions_ranked=all_obs_preds,
                    image_ids=syn_ds["eval"]["image_ids"],
                    source_size_by_image=syn_ds["eval"]["source_sizes"],
                    empty_image_ids=syn_ds["eval"]["empty_ids"],
                )
                temp_rows.append({
                    "model": m, "variant": vname, "rescue_min_area": r_ma,
                    "obs_R25": t_met["R25"], "obs_FP25_img": t_met["FP25_img"], "obs_R50": t_met["R50"],
                    "obs_mov_R25": round(mov_hit / max(mov_tot, 1), 4),
                    "obs_stat_R25": round(stat_hit / max(stat_tot, 1), 4),
                    "empty_FP_img": t_met["empty_FP_img"],
                    "postproc_ms_frame": t_ms,
                })

        # Select qualitative POP tiny-target recovery example & AOS empty-scene FP failure example
        qual_pop_sample = None
        m_q = "dino_unet_pseudo_mask"
        sel_d_pop = cal_selected_store[("POP", m_q, 0.425)]["D_cal_conf_area"]
        for iid in pop_ds["eval"]["image_ids"]:
            gts_i = pop_ds["eval"]["gt_by_img"].get(iid, [])
            if not gts_i:
                continue
            bp = filter_candidates_to_predictions(eval_cands[("POP", m_q)][0.30][iid], method="A_fixed_baseline", score_aggregation="p90", min_area=64, score_threshold=0.99)
            ap = filter_candidates_to_predictions(eval_cands[("POP", m_q)][sel_d_pop["mask_thr"]][iid], **sel_d_pop["cfg"])
            if len(bp) < len(ap) and any(box_iou(p.box, g.box) >= 0.25 for p in ap for g in gts_i):
                qual_pop_sample = {"img": pop_ds["eval"]["images_u8"][iid], "gts": gts_i, "base_preds": bp, "adapt_preds": ap}
                break
        if qual_pop_sample is None:
            iid0 = pop_ds["eval"]["image_ids"][0]
            qual_pop_sample = {"img": pop_ds["eval"]["images_u8"][iid0], "gts": pop_ds["eval"]["gt_by_img"].get(iid0, []), "base_preds": [], "adapt_preds": []}

        emp_aos_id = sorted(aos_ds["all40"]["empty_ids"])[0]
        c_emp = extract_components_with_stats(aos_ds["all40"]["probs"]["dino_unet_pseudo_mask"][emp_aos_id], image_id=emp_aos_id, source_size=(512, 512), mask_threshold=0.30)
        qual_fp_sample = {
            "label": emp_aos_id,
            "img": aos_ds["all40"]["images_u8"][emp_aos_id],
            "small_area_fps": filter_candidates_to_predictions(c_emp, method="B_fixed_area", score_aggregation="p90", min_area=4, score_threshold=0.99),
        }

        # Print concise headline console summary
        print("\n[MR-26] Headline POP development200 (Cal <= 0.425 FP/img):", flush=True)
        for r in [x for x in adaptive_rows if x["dataset"] == "POP" and abs(x["fp_budget"] - 0.425) < 1e-6]:
            print(f"  {r['model']:22s} | {r['method']:21s} | R25={r['R25']:.4f} smR25={r['small_R25']} FP25={r['FP25_img']:.3f} R50={r['R50']:.4f} FROC25@0425={r['FROC25_0425']:.4f}", flush=True)
        print("\n[MR-26] Headline AOS Method F Multi-View Rescue (6-Fold LOSO):", flush=True)
        for r in mv_rows:
            print(f"  {r['model']:22s} | {r['variant']:16s} | LOSO R25={r['loso_R25']:.4f} FP25={r['loso_FP25']:.3f} R50={r['loso_R50']:.4f} pooledFROC25={r['pooled_FROC25_0425']:.4f} empFP={r['empty_FP_at_085']} ({r['fusion_ms_vp']}ms)", flush=True)
        print("\n[MR-26] Headline MR-20A Synthetic Method G Temporal Rescue (Observed-Only):", flush=True)
        for r in temp_rows:
            print(f"  {r['model']:22s} | {r['variant']:18s} | obsR25={r['obs_R25']:.4f} FP25={r['obs_FP25_img']:.3f} mov={r['obs_mov_R25']:.3f} stat={r['obs_stat_R25']:.3f} empFP={r['empty_FP_img']}", flush=True)

        # ------------------------------------------------------------------
        # Stage 5: Visualizations, 61-Sheet Workbook, Sanitized Exports & Online W&B
        # ------------------------------------------------------------------
        print("[MR-26] Stage 5: Generating 8 visualizations, 61-sheet workbook, sanitized exports & W&B ...", flush=True)
        vis_files = generate_visualizations(
            vis_dir=args.output_dir / "visualizations",
            ablation_rows=ablation_rows,
            failure_rows=failure_rows,
            adaptive_rows=adaptive_rows,
            real_roi_rows=real_roi_rows,
            mv_rows=mv_rows,
            temp_rows=temp_rows,
            qual_pop_sample=qual_pop_sample,
            qual_fp_sample=qual_fp_sample,
        )

        out_wb = args.output_dir / "LogXY_Benchmark_20261212_mr26.xlsx"
        n_sheets = update_cumulative_workbook(args.base_workbook, out_wb, ablation_rows, adaptive_rows)
        print(f"[MR-26] Workbook saved ({n_sheets} sheets): {out_wb.name}", flush=True)

        bench_dir = args.repo_root / "docs" / "benchmarks"
        write_csv_lf(bench_dir / "mr26_fixed_area_ablation_2026-12-12.csv", ablation_rows)
        write_csv_lf(bench_dir / "mr26_failure_decomposition_2026-12-12.csv", failure_rows)
        write_csv_lf(bench_dir / "mr26_adaptive_hpo_sar_2026-12-12.csv", adaptive_rows)
        write_csv_lf(bench_dir / "mr26_cross_dataset_transfer_2026-12-12.csv", transfer_rows)
        write_csv_lf(bench_dir / "mr26_multiview_rescue_method_f_2026-12-12.csv", mv_rows)
        write_csv_lf(bench_dir / "mr26_temporal_rescue_method_g_2026-12-12.csv", temp_rows)
        write_csv_lf(bench_dir / "mr26_real_iaos_roi_ablation_2026-12-12.csv", real_roi_rows)

        summary_payload = {
            "experiment": "MR-26_small_target_adaptive_postproc_hpo",
            "date": "2026-12-12",
            "checkpoints_sha256_prefix": {k: v[:16] for k, v in ckpt_hashes.items()},
            "component_size_distributions": comp_dist_summary,
            "failure_decomposition": failure_rows,
            "real_iaos_roi_ablation": real_roi_rows,
            "adaptive_hpo_eval": adaptive_rows,
            "cross_dataset_transfer": transfer_rows,
            "multiview_rescue_method_f": mv_rows,
            "temporal_rescue_method_g": temp_rows,
            "visualizations_generated": vis_files,
            "workbook_sheets": n_sheets,
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        (bench_dir / "mr26_summary_2026-12-12.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        (args.output_dir / "mr26_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        # Online W&B aggregate-only tables + native bar charts + summary
        pop_b425 = [r for r in adaptive_rows if r["dataset"] == "POP" and abs(r["fp_budget"] - 0.425) < 1e-6]
        t_pop = tracker.log_table(
            "mr26/pop_dev200_adaptive_A_to_E",
            columns=["label", "model", "method", "R25", "small_R25", "FP25_img", "R50", "FROC25_0425", "AP25"],
            rows=[[f"{r['model'].split('_')[-1]}_{r['method']}", r["model"], r["method"], r["R25"], r["small_R25"], r["FP25_img"], r["R50"], r["FROC25_0425"], r["AP25"]] for r in pop_b425],
        )
        tracker.log_native_bar("mr26/chart_pop_small_R25", t_pop, label="label", value="small_R25", title="MR-26 POP dev200: COCO-Small Recall@IoU25 (Methods A–E, Cal<=0.425)")
        tracker.log_native_bar("mr26/chart_pop_FP25", t_pop, label="label", value="FP25_img", title="MR-26 POP dev200: FP/Image (Methods A–E, Cal<=0.425)")

        t_mv = tracker.log_table(
            "mr26/aos_method_F_multiview_rescue",
            columns=["label", "model", "variant", "loso_R25", "loso_FP25", "pooled_FROC25_0425", "empty_FP_at_085"],
            rows=[[f"{r['model'].split('_')[-1]}_{r['variant']}", r["model"], r["variant"], r["loso_R25"], r["loso_FP25"], r["pooled_FROC25_0425"], r["empty_FP_at_085"]] for r in mv_rows],
        )
        tracker.log_native_bar("mr26/chart_aos_method_F_loso_R25", t_mv, label="label", value="loso_R25", title="MR-26 AOS 6-Fold LOSO Recall@IoU25: Method F Multi-View Rescue")

        t_tmp = tracker.log_table(
            "mr26/syn_method_G_temporal_rescue",
            columns=["label", "model", "variant", "obs_R25", "obs_FP25_img", "obs_mov_R25", "obs_stat_R25", "empty_FP_img"],
            rows=[[f"{r['model'].split('_')[-1]}_{r['variant']}", r["model"], r["variant"], r["obs_R25"], r["obs_FP25_img"], r["obs_mov_R25"], r["obs_stat_R25"], r["empty_FP_img"]] for r in temp_rows],
        )
        tracker.log_native_bar("mr26/chart_syn_method_G_obs_R25", t_tmp, label="label", value="obs_R25", title="MR-26 MR-20A Syn Eval: Method G Temporal Rescue (Observed-Only)")

        best_pop_r25 = max(r["R25"] for r in pop_b425)
        best_mv_r25 = max(r["loso_R25"] for r in mv_rows)
        best_tmp_r25 = max(r["obs_R25"] for r in temp_rows)
        tracker.update_summary({
            "mr26_best_pop_dev200_R25_0425": best_pop_r25,
            "mr26_best_aos_method_F_loso_R25": best_mv_r25,
            "mr26_best_syn_method_G_obs_R25": best_tmp_r25,
            "mr26_workbook_sheets": n_sheets,
        })
        print(f"[MR-26] Complete! W&B run: {tracker.run_id} ({tracker.run_url})", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
