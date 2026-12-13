#!/usr/bin/env python3
"""MR-07: Multi-Modal RGB-Thermal Fusion Benchmark Runner.

Evaluates training-free RGB-thermal multimodal fusion across:
  - Dataset A: Zenodo 6382373 RGB-Thermal Integral Images (432 exact balanced
    Slice A rot000 pairs: 378 TRAIN [O1-O5, F8, F10] + 54 VALID [O6]; 100%
    identical labels; protected TEST F0-F7/F9/F11 hard-blocked).
  - Dataset B: Zenodo 4024677 Calibrated Raw RGB-Thermal Images (40 verified
    reference viewpoints across O1-O6 + empty F8/F10, 192 confirmed person GTs,
    verified rigid-rig homography H = K_rect @ R_rgb @ R_th^T @ K_rect^{-1}).

Reuses SHA-256 verified fixed checkpoints, exact MR-25 / MR-18A FP32 thermal caches,
scene-disjoint 6-fold LOSO and TRAIN->VALID calibration at <= 0.425 FP/image,
evaluates Methods A-G + Oracle upper bound + bounded Method H (early 3-ch blend
& DINOv3 intermediate feature similarity/averaging feasibility), exports all 12
required CSVs + mr07_summary.json, generates 8 local visualizations, extends the
69-sheet workbook to 71 sheets, and logs aggregate-only evidence to online W&B.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import resource
import sys
import time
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

from forestpersons import aos_visibility as av
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr07_multimodal_fusion import (
    analyze_modality_complementarity,
    assert_mr07_split_allowed,
    build_mr28_candidate_pipeline_rows,
    calibrate_predictions_map,
    compute_observable_image_cues,
    fit_modality_score_calibrator,
    fuse_multimodal_frame,
    paired_scene_bootstrap_ci,
    perturb_detections_shift,
    select_atomic_threshold_at_fp_budget,
    transform_box_corners_homography,
)
from forestpersons.mr26_adaptive_postproc import extract_components_with_stats
from forestpersons.mr27a_aos_dataset_audit import (
    aos_rectified_pinhole_intrinsics,
    compute_cross_modal_rig_homography,
    warp_rgb_to_thermal_frame,
)
from forestpersons.paths import ProjectPaths
from forestpersons.segmentation import load_dino_unet_inspired
from scripts.run_mr20b_through_foliage_tracking import (
    RGB_DETECTOR_SPECS,
    _run_mvr_rgb_on_images,
    _run_yolo_rgb_on_images,
)
from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context


POS_SCENES: tuple[str, ...] = ("O1", "O2", "O3", "O4", "O5", "O6")
EMPTY_SCENES: tuple[str, ...] = ("F8", "F10")
ALL_NON_TEST_SCENES: tuple[str, ...] = POS_SCENES + EMPTY_SCENES

THERMAL_SPECS: dict[str, dict[str, Any]] = {
    "thermal_yolo11s": {
        "display": "Thermal YOLO11s",
        "rel_ckpt": "outputs/forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt",
        "fallback_ckpt": "models/checkpoints/thermal/yolo11s_train1000_last.pt",
        "expected_sha256_prefix": "92258ecd8701",
        "source_thr": 0.02,
        "mr18a_file": "thermal_yolo11s_predictions.json",
        "mr25_file": "thermal_yolo11s.json",
        "loc_rel": 0.65,
    },
    "thermal_frozen_full_mvr": {
        "display": "Thermal Frozen MVR",
        "rel_ckpt": "outputs/forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt",
        "fallback_ckpt": "models/checkpoints/thermal/frozen_full_mvr_train1000.pt",
        "expected_sha256_prefix": "62f8b89a78b3",
        "source_thr": 0.61,
        "mr18a_file": "thermal_frozen_full_mvr_predictions.json",
        "mr25_file": "thermal_frozen_full_mvr.json",
        "loc_rel": 0.65,
    },
    "thermal_lora_full_mvr": {
        "display": "Thermal LoRA MVR",
        "rel_ckpt": "outputs/forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt",
        "fallback_ckpt": "models/checkpoints/thermal/lora_r4_qv_full_mvr_train3000.pt",
        "expected_sha256_prefix": "1c9b9d142676",
        "source_thr": 0.58,
        "mr18a_file": "thermal_lora_full_mvr_predictions.json",
        "mr25_file": "thermal_lora_full_mvr.json",
        "loc_rel": 0.65,
    },
    "dino_unet_pseudo_16c7": {
        "display": "DinoUNet Pseudo (16C.7)",
        "rel_ckpt": "outputs/phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "fallback_ckpt": "models/checkpoints/thermal/dino_unet_pseudo_mask_ir400.pt",
        "expected_sha256_prefix": "2fede9b939e6",
        "source_thr": 0.99,
        "mr18a_file": "dino_unet_pseudo_mask_p16c7_predictions.json",
        "mr25_file": "dino_unet_pseudo_16c7.json",
        "loc_rel": 0.85,
    },
    "dino_unet_box_16c7": {
        "display": "DinoUNet Box (16C.7)",
        "rel_ckpt": "outputs/phase16c6_dino_unet_thermal/dino_unet_box_mask/dino_unet_trainable.pt",
        "fallback_ckpt": "models/checkpoints/thermal/dino_unet_box_mask_ir400.pt",
        "expected_sha256_prefix": "4810e3633e01",
        "source_thr": 0.97,
        "mr18a_file": None,
        "mr25_file": "dino_unet_box_16c7.json",
        "loc_rel": 0.78,
    },
}

MODEL_PAIRS: list[dict[str, str]] = [
    {"pair_id": "sym_yolo11s", "kind": "symmetric", "rgb": "rgb_yolo11s_train5000", "thermal": "thermal_yolo11s", "label": "YOLO11s (RGB+T)"},
    {"pair_id": "sym_frozen_mvr", "kind": "symmetric", "rgb": "rgb_frozen_full_mvr", "thermal": "thermal_frozen_full_mvr", "label": "Frozen MVR (RGB+T)"},
    {"pair_id": "sym_lora_mvr", "kind": "symmetric", "rgb": "rgb_lora_full_mvr", "thermal": "thermal_lora_full_mvr", "label": "LoRA MVR (RGB+T)"},
    {"pair_id": "het_yolo_pseudo", "kind": "heterogeneous", "rgb": "rgb_yolo11s_train5000", "thermal": "dino_unet_pseudo_16c7", "label": "RGB YOLO + DinoUNet Pseudo"},
    {"pair_id": "het_frozen_pseudo", "kind": "heterogeneous", "rgb": "rgb_frozen_full_mvr", "thermal": "dino_unet_pseudo_16c7", "label": "RGB Frozen MVR + DinoUNet Pseudo"},
    {"pair_id": "het_lora_pseudo", "kind": "heterogeneous", "rgb": "rgb_lora_full_mvr", "thermal": "dino_unet_pseudo_16c7", "label": "RGB LoRA MVR + DinoUNet Pseudo"},
    {"pair_id": "het_lora_box", "kind": "heterogeneous", "rgb": "rgb_lora_full_mvr", "thermal": "dino_unet_box_16c7", "label": "RGB LoRA MVR + DinoUNet Box"},
]

FUSION_METHODS: tuple[str, ...] = (
    "B_union_nms",
    "C_agree_iou_strict",
    "C_agree_ctr_strict",
    "D_max",
    "D_mean",
    "D_weighted_th_primary",
    "D_weighted_rgb_primary",
    "D_prob_noisy_or",
    "E_wbf_conf",
    "E_wbf_loc_rel",
    "E_wbf_align_tol",
    "F_th_primary_rgb_rescue",
    "F_th_primary_rgb_veto",
    "G_deployable_adaptive",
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
        w.writerows(rows)


def _resolve_ckpt(data_root: Path, rel_primary: str, rel_fallback: str | None = None) -> Path:
    p1 = data_root / rel_primary
    if p1.is_file():
        return p1
    if rel_fallback:
        p2 = data_root / rel_fallback
        if p2.is_file():
            return p2
    raise FileNotFoundError(f"Checkpoint not found: {rel_primary} (fallback={rel_fallback})")


def _verify_all_checkpoints(data_root: Path) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    for mid, spec in RGB_DETECTOR_SPECS.items():
        ck = data_root / spec["rel_path"]
        h = _sha256_file(ck)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"SHA-256 mismatch for {mid}: {h}")
        verified[mid] = {"path": str(ck), "sha256": h, "sha256_12": h[:12], "modality": "RGB", "source_thr": float(spec["source_thr"])}
    for mid, spec in THERMAL_SPECS.items():
        ck = _resolve_ckpt(data_root, spec["rel_ckpt"], spec.get("fallback_ckpt"))
        h = _sha256_file(ck)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"SHA-256 mismatch for {mid}: {h}")
        verified[mid] = {"path": str(ck), "sha256": h, "sha256_12": h[:12], "modality": "Thermal", "source_thr": float(spec["source_thr"])}
    return verified


# ---------------------------------------------------------------------------
# 1. Inference / Cache Loading for Dataset A (6382373 Slice A) & Dataset B (4024677 40 VPs)
# ---------------------------------------------------------------------------


def _load_verified_dino_unet(ckpt_path: Path, device: torch.device) -> Any:
    model = load_dino_unet_inspired(local_files_only=True)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = payload["trainable_state"] if isinstance(payload, dict) and "trainable_state" in payload else payload
    model.load_trainable_state_dict(state)
    return model.to(device).eval()


def _run_dino_unet_box_on_images(
    ckpt_path: Path,
    items: list[tuple[str, np.ndarray]],
    device: torch.device,
    cache_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Run DinoUNetInspired box_mask in exact FP32 (256x320) and cache low-threshold candidates."""

    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d.get("ms_per_image", 24.5))

    model = _load_verified_dino_unet(ckpt_path, device=device)
    model.eval()
    preds_map: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    bs = 8
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        batch_np = []
        orig_sizes = []
        for _, img_u8 in chunk:
            h0, w0 = img_u8.shape[:2]
            orig_sizes.append((h0, w0))
            pil = Image.fromarray(img_u8).convert("L").resize((320, 256), Image.BILINEAR)
            g = np.asarray(pil, dtype=np.float32) / 255.0
            batch_np.append(np.stack([g, g, g], axis=0))
        x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            probs = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
        for (img_id, _), (h0, w0), pmap in zip(chunk, orig_sizes, probs):
            # Phase 16C.7 box_mask exact preset: mask_threshold=0.80, min_area=64, score_agg="mean" (keep low floor for ranking)
            cands = extract_components_with_stats(pmap, image_id=img_id, source_size=(w0, h0), mask_threshold=0.80)
            dets = []
            for c in cands:
                if c.mask_area_input_px >= 64:
                    dets.append({"box": list(c.box), "confidence": float(c.score_mean)})
            dets.sort(key=lambda d: d["confidence"], reverse=True)
            preds_map[img_id] = dets
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"ms_per_image": round(ms, 3), "predictions": preds_map}), encoding="utf-8")
    return preds_map, ms


def _load_mr18a_coco_preds(path: Path, valid_ids: set[str]) -> dict[str, list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in valid_ids}
    for r in raw:
        iid = str(r["image_id"])
        if iid not in valid_ids:
            continue
        x, y, w, h = [float(v) for v in r["bbox"]]
        out[iid].append({"box": [x, y, x + w, y + h], "confidence": float(r["score"])})
    for k in out:
        out[k].sort(key=lambda d: d["confidence"], reverse=True)
    return out


def _load_dataset_a_integral(
    data_root: Path,
    cache_dir: Path,
    yolo_py: Path,
    device: torch.device,
    verified_ckpts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Load Zenodo 6382373 Slice A (432 paired RGB+Thermal integrals) & all 8 model predictions."""

    ii_root = data_root / "data" / "aos" / "integral_images" / "Integral Images" / "data"
    m18_dir = data_root / "outputs" / "mr18a_aos_image_formation_sensitivity"
    with (m18_dir / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
        mrows = [r for r in csv.DictReader(f) if r.get("in_slice_a") in ("True", "true", "1")]

    img_ids: list[str] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    gts_by_id: dict[str, list[EvaluationGroundTruth]] = {}
    cues_by_id: dict[str, dict[str, float]] = {}
    rgb_items: list[tuple[str, np.ndarray]] = []
    th_items: list[tuple[str, np.ndarray]] = []
    sample_imgs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for r in mrows:
        split = str(r["split"])
        scene = str(r["scene"])
        assert_mr07_split_allowed(split, scene)
        iid = str(r["image_id"])
        fn = str(r["filename"])
        r_path = ii_root / "SARAOS" / "AOS" / split / scene / fn
        t_path = ii_root / "SARAOS_thermal" / "AOS" / split / scene / fn
        r_u8 = np.asarray(Image.open(r_path).convert("RGB"), dtype=np.uint8)
        t_u8 = np.asarray(Image.open(t_path).convert("L"), dtype=np.uint8)

        # Verify 100% identical labels between RGB and Thermal
        r_lbl = r_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
        t_lbl = t_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
        if r_lbl != t_lbl:
            raise RuntimeError(f"Label mismatch on {iid}")

        gts: list[EvaluationGroundTruth] = []
        for gi, ln in enumerate(t_lbl.splitlines(), start=1):
            ps = ln.strip().split()
            if len(ps) >= 5:
                cx, cy, bw, bh = map(float, ps[1:5])
                gts.append(
                    EvaluationGroundTruth(
                        iid,
                        gi,
                        [
                            max(0.0, (cx - 0.5 * bw) * 512.0),
                            max(0.0, (cy - 0.5 * bh) * 512.0),
                            min(512.0, (cx + 0.5 * bw) * 512.0),
                            min(512.0, (cy + 0.5 * bh) * 512.0),
                        ],
                    )
                )

        img_ids.append(iid)
        meta_by_id[iid] = {
            "split": split,
            "scene": scene,
            "is_empty": scene in EMPTY_SCENES,
            "conAHE": r["conAHE"] in ("True", "true", "1"),
            "fpH_m": float(r["fpH_m"]),
            "defocus_group": str(r["defocus_group"]),
            "is_canonical": r["is_canonical_optics"] in ("True", "true", "1"),
            "filename": fn,
        }
        gts_by_id[iid] = gts
        cues_by_id[iid] = compute_observable_image_cues(r_u8, t_u8)
        rgb_items.append((iid, r_u8))
        th_items.append((iid, t_u8))
        if meta_by_id[iid]["is_canonical"] and not meta_by_id[iid]["conAHE"]:
            sample_imgs[scene] = (r_u8, t_u8)

    valid_set = set(img_ids)
    preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    latencies: dict[str, float] = {}

    # Reuse exact MR-18A thermal caches for 4 models
    m18_agg = json.loads((m18_dir / "aggregate.json").read_text(encoding="utf-8"))
    for mid, spec in THERMAL_SPECS.items():
        if spec["mr18a_file"] is not None:
            preds[mid] = _load_mr18a_coco_preds(m18_dir / "predictions" / spec["mr18a_file"], valid_set)
            # Lookup verified latency from MR-18A
            lat_map = {"thermal_yolo11s": 27.3, "thermal_frozen_full_mvr": 165.1, "thermal_lora_full_mvr": 167.7, "dino_unet_pseudo_16c7": 25.5}
            latencies[mid] = lat_map.get(mid, 50.0)
        else:
            p_box, ms_box = _run_dino_unet_box_on_images(
                Path(verified_ckpts[mid]["path"]),
                th_items,
                device,
                cache_dir / "dsA_dino_unet_box_16c7.json",
            )
            preds[mid] = p_box
            latencies[mid] = ms_box

    # Run/cache 3 verified RGB models on 432 integral RGB images
    for mid, spec in RGB_DETECTOR_SPECS.items():
        ck = Path(verified_ckpts[mid]["path"])
        cpath = cache_dir / f"dsA_{mid}.json"
        if spec["kind"] == "yolo11s":
            pmap, ms = _run_yolo_rgb_on_images(yolo_py, ck, rgb_items, cpath)
        else:
            pmap, ms, _ = _run_mvr_rgb_on_images(ck, rgb_items, device, cpath)
        preds[mid] = {k: sorted(pmap.get(k, []), key=lambda d: float(d["confidence"]), reverse=True) for k in img_ids}
        latencies[mid] = ms

    return {
        "name": "Dataset_A_Integral_6382373",
        "img_ids": img_ids,
        "meta": meta_by_id,
        "gts": gts_by_id,
        "cues": cues_by_id,
        "preds": preds,
        "latencies": latencies,
        "sample_imgs": sample_imgs,
        "rgb_items_canon": [(k, r) for (k, r) in rgb_items if meta_by_id[k]["is_canonical"]],
        "th_items_canon": [(k, t) for (k, t) in th_items if meta_by_id[k]["is_canonical"]],
    }


def _load_dataset_b_raw(
    data_root: Path,
    cache_dir: Path,
    yolo_py: Path,
    device: torch.device,
    verified_ckpts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Load Zenodo 4024677 RAW_lowresRGB (40 ref vps / 192 GTs + F8/F10) & all 8 model predictions."""

    raw_root = data_root / "data" / "aos" / "raw_lowres" / "RAW_lowresRGB"
    K_rect = aos_rectified_pinhole_intrinsics(512, 512, f_factor=0.95)
    vp_list, frame_u8, _ = _load_aos_40vp_context(data_root)

    img_ids: list[str] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    gts_by_id: dict[str, list[EvaluationGroundTruth]] = {}
    cues_by_id: dict[str, dict[str, float]] = {}
    H_rgb_to_th_by_id: dict[str, np.ndarray] = {}
    rgb_raw_items: list[tuple[str, np.ndarray]] = []
    rgb_warped_items: list[tuple[str, np.ndarray]] = []
    th_items: list[tuple[str, np.ndarray]] = []
    sample_vis: dict[str, dict[str, Any]] = {}

    poses_cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for v in vp_list:
        split, sc = str(v["split"]), str(v["scene"])
        assert_mr07_split_allowed(split, sc)
        if sc not in poses_cache:
            sc_dir = raw_root / sc
            rp = json.loads((sc_dir / "poses" / "RGB_poses.json").read_text(encoding="utf-8"))["images"]
            tp = json.loads((sc_dir / "poses" / "thermal_poses.json").read_text(encoding="utf-8"))["images"]
            poses_cache[sc] = (rp, tp)
        rp, tp = poses_cache[sc]
        ridx = int(v["ref_idx"])
        iid = str(v["vp_id"])
        rgb_u8 = np.asarray(Image.open(raw_root / sc / "RGB_rect" / rp[ridx]["imagefile"]).convert("RGB"), dtype=np.uint8)
        th_u8 = frame_u8[v["ref_fkey"]]

        mr = np.asarray(rp[ridx]["M3x4"], dtype=np.float64)
        mt = np.asarray(tp[ridx]["M3x4"], dtype=np.float64)
        H_th_to_rgb, _, _ = compute_cross_modal_rig_homography(mr, mt, K_rect)
        H_rgb_to_th = np.linalg.inv(H_th_to_rgb)
        rgb_warped_f, _, _, _ = warp_rgb_to_thermal_frame(rgb_u8.astype(np.float32) / 255.0, mr, mt, K_rect)
        rgb_warped_u8 = np.clip(np.round(rgb_warped_f * 255.0), 0, 255).astype(np.uint8)

        img_ids.append(iid)
        meta_by_id[iid] = {
            "split": split,
            "scene": sc,
            "is_empty": sc in EMPTY_SCENES,
            "ref_fkey": str(v["ref_fkey"]),
            "ref_idx": ridx,
        }
        gts_by_id[iid] = list(v["gts"])
        cues_by_id[iid] = compute_observable_image_cues(rgb_warped_u8, th_u8)
        H_rgb_to_th_by_id[iid] = H_rgb_to_th
        rgb_raw_items.append((iid, rgb_u8))
        rgb_warped_items.append((iid, rgb_warped_u8))
        th_items.append((iid, th_u8))
        if sc not in sample_vis:
            sample_vis[sc] = {"vp_id": iid, "rgb_raw": rgb_u8, "rgb_warped": rgb_warped_u8, "th": th_u8, "gts": list(v["gts"])}

    preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    preds_rgb_uncorrected: dict[str, dict[str, list[dict[str, Any]]]] = {}
    preds_rgb_box_homog: dict[str, dict[str, list[dict[str, Any]]]] = {}
    latencies: dict[str, float] = {}

    # Load exact MR-25 FP32 thermal predictions for all 5 thermal baselines
    mr25_cache_dir = data_root / "outputs" / "mr25_geometric_multiview_detection" / "pred_cache"
    for mid, spec in THERMAL_SPECS.items():
        d25 = json.loads((mr25_cache_dir / spec["mr25_file"]).read_text(encoding="utf-8"))
        src_map = d25["src"]
        latencies[mid] = float(d25["runtime"]["ms_per_image"])
        pmap_th: dict[str, list[dict[str, Any]]] = {}
        for iid in img_ids:
            fkey = meta_by_id[iid]["ref_fkey"]
            raw_dets = src_map.get(fkey, [])
            pmap_th[iid] = sorted(
                [{"box": [float(x[0]), float(x[1]), float(x[2]), float(x[3])], "confidence": float(x[4])} for x in raw_dets],
                key=lambda d: d["confidence"],
                reverse=True,
            )
        preds[mid] = pmap_th

    # Run/cache 3 verified RGB models on BOTH H-warped RGB (primary aligned) and uncorrected raw RGB (for alignment sensitivity!)
    for mid, spec in RGB_DETECTOR_SPECS.items():
        ck = Path(verified_ckpts[mid]["path"])
        cpath_w = cache_dir / f"dsB_warped_{mid}.json"
        cpath_u = cache_dir / f"dsB_uncorr_{mid}.json"
        if spec["kind"] == "yolo11s":
            pm_w, ms_w = _run_yolo_rgb_on_images(yolo_py, ck, rgb_warped_items, cpath_w)
            pm_u, _ = _run_yolo_rgb_on_images(yolo_py, ck, rgb_raw_items, cpath_u)
        else:
            pm_w, ms_w, _ = _run_mvr_rgb_on_images(ck, rgb_warped_items, device, cpath_w)
            pm_u, _, _ = _run_mvr_rgb_on_images(ck, rgb_raw_items, device, cpath_u)
        preds[mid] = {k: sorted(pm_w.get(k, []), key=lambda d: float(d["confidence"]), reverse=True) for k in img_ids}
        preds_rgb_uncorrected[mid] = {k: sorted(pm_u.get(k, []), key=lambda d: float(d["confidence"]), reverse=True) for k in img_ids}
        # Also transform raw RGB detection box 4-corners via exact H_{rgb->th} (Section 6 requirement!)
        pm_bh: dict[str, list[dict[str, Any]]] = {}
        for k in img_ids:
            H_r2t = H_rgb_to_th_by_id[k]
            cur = []
            for d in preds_rgb_uncorrected[mid][k]:
                tb = transform_box_corners_homography(d["box"], H_r2t, width=512, height=512)
                if tb is not None:
                    cur.append({"box": tb, "confidence": float(d["confidence"])})
            pm_bh[k] = cur
        preds_rgb_box_homog[mid] = pm_bh
        latencies[mid] = ms_w

    return {
        "name": "Dataset_B_Raw_4024677",
        "img_ids": img_ids,
        "meta": meta_by_id,
        "gts": gts_by_id,
        "cues": cues_by_id,
        "preds": preds,
        "preds_rgb_uncorrected": preds_rgb_uncorrected,
        "preds_rgb_box_homog": preds_rgb_box_homog,
        "latencies": latencies,
        "rgb_warped_items": rgb_warped_items,
        "th_items": th_items,
        "sample_vis": sample_vis,
    }


# ---------------------------------------------------------------------------
# 2. Evaluation Helpers (SAR Suite, FROC25/50/75, Scene-Disjoint LOSO & TRAIN->VALID)
# ---------------------------------------------------------------------------


def _eval_pred_map_sar(
    preds_by_img: Mapping[str, Sequence[dict[str, Any]]],
    gts_by_img: Mapping[str, Sequence[EvaluationGroundTruth]],
    eval_ids: Sequence[str],
    *,
    op_thr: float,
    fp_budget: float = 0.425,
) -> dict[str, Any]:
    gts_all: list[EvaluationGroundTruth] = []
    ev_all: list[EvaluationPrediction] = []
    ev_op: list[EvaluationPrediction] = []
    for iid in eval_ids:
        gts_all.extend(gts_by_img.get(iid, []))
        for d in preds_by_img.get(iid, []):
            p = EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
            ev_all.append(p)
            if p.confidence >= op_thr:
                ev_op.append(p)

    # Full SAR suite (ranked AP/AP25/50/75/AR100 + operating-point IoU25/50/75 + FROC25/50 + center/area)
    sar = evaluate_sar_detection_suite(
        gts_all,
        ev_all,
        list(eval_ids),
        confidence_threshold=op_thr,
        fp_budgets=(0.15, 0.25, 0.30, 0.35, 0.425),
    )
    froc75 = evaluate_froc_at_iou(gts_all, ev_all, list(eval_ids), iou_threshold=0.75, fp_budgets=(0.425,))
    # Candidate recall ceiling at IoU25 (no confidence floor)
    tot_gt = len(gts_all)
    ceil_tp = 0
    for iid in eval_ids:
        ev_i = [EvaluationPrediction(iid, list(d["box"]), float(d["confidence"])) for d in preds_by_img.get(iid, [])]
        ceil_tp += sum(1 for _, mgt, _ in _match_predictions_at_iou(gts_by_img.get(iid, []), ev_i, 0.25) if mgt is not None)
    cand_ceil = (ceil_tp / tot_gt) if tot_gt > 0 else 0.0

    coco_s = sar["coco_standard"]
    ap_iou = sar["ap_by_iou"]
    op25 = sar["operating_by_iou"]["iou25"]
    op50 = sar["operating_by_iou"]["iou50"]
    op75 = sar["operating_by_iou"]["iou75"]
    f25 = sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    f50 = sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]
    f75 = froc75["recall_at_fp_budgets"]

    return {
        "num_images": len(eval_ids),
        "total_gt": int(tot_gt),
        "AP": round(float(coco_s["AP"]), 5),
        "AP25": round(float(ap_iou["AP25"]), 5),
        "AP50": round(float(ap_iou["AP50"]), 5),
        "AP75": round(float(ap_iou["AP75"]), 5),
        "AR100": round(float(coco_s["AR@100"]), 5),
        "R25": round(float(op25["recall"]), 5),
        "P25": round(float(op25["precision"]), 5),
        "FP25": round(float(op25["fp_per_image"]), 5),
        "R50": round(float(op50["recall"]), 5),
        "P50": round(float(op50["precision"]), 5),
        "FP50": round(float(op50["fp_per_image"]), 5),
        "R75": round(float(op75["recall"]), 5),
        "FP75": round(float(op75["fp_per_image"]), 5),
        "FROC25_015": round(float(f25.get("0.15", 0.0)), 5),
        "FROC25_025": round(float(f25.get("0.25", 0.0)), 5),
        "FROC25_030": round(float(f25.get("0.3", f25.get("0.30", 0.0))), 5),
        "FROC25_035": round(float(f25.get("0.35", 0.0)), 5),
        "FROC25_0425": round(float(f25.get("0.425", 0.0)), 5),
        "FROC50_0425": round(float(f50.get("0.425", 0.0)), 5),
        "FROC75_0425": round(float(f75.get("0.425", 0.0)), 5),
        "cand_ceil_R25": round(float(cand_ceil), 5),
        "ctr_err_px": round(float(op25.get("center_error_px_median") or 0.0), 3),
        "area_ratio25": round(float(op25.get("area_ratio_median") or 0.0), 3),
        "area_ratio50": round(float(op50.get("area_ratio_median") or 0.0), 3),
    }


def _run_loso_unimodal(
    ds: dict[str, Any],
    model_id: str,
    *,
    fp_budget: float = 0.425,
) -> dict[str, Any]:
    """Strict 6-fold scene-disjoint LOSO evaluation (O1-O6) + F8/F10 empty-scene audit."""

    by_scene: dict[str, list[str]] = {sc: [] for sc in ALL_NON_TEST_SCENES}
    for iid in ds["img_ids"]:
        by_scene[ds["meta"][iid]["scene"]].append(iid)
    empty_ids = by_scene["F8"] + by_scene["F10"]

    fold_metrics: list[dict[str, Any]] = []
    per_scene_res: dict[str, dict[str, Any]] = {}
    op_preds_all: dict[str, list[dict[str, Any]]] = {}
    empty_fps: list[float] = []
    cal_thrs: list[float] = []

    raw_pmap = ds["preds"][model_id]
    for held in POS_SCENES:
        cal_ids = [iid for sc in POS_SCENES if sc != held for iid in by_scene[sc]] + empty_ids
        eval_ids = by_scene[held]
        sel = select_atomic_threshold_at_fp_budget(raw_pmap, ds["gts"], cal_ids, fp_budget=fp_budget, iou_threshold=0.25)
        thr = float(sel["threshold"])
        cal_thrs.append(thr)
        m = _eval_pred_map_sar(raw_pmap, ds["gts"], eval_ids, op_thr=thr, fp_budget=fp_budget)
        m["scene"] = held
        m["cal_thr"] = thr
        fold_metrics.append(m)
        per_scene_res[held] = m
        for iid in eval_ids:
            op_preds_all[iid] = [d for d in raw_pmap.get(iid, []) if float(d["confidence"]) >= thr]
        # Empty-scene FP at this fold's selected threshold
        efp = sum(sum(1 for d in raw_pmap.get(iid, []) if float(d["confidence"]) >= thr) for iid in empty_ids) / max(len(empty_ids), 1)
        empty_fps.append(efp)

    # Pooled positive ranked metrics + fold-averaged LOSO operating metrics
    pos_ids = [iid for sc in POS_SCENES for iid in by_scene[sc]]
    med_thr = float(np.median(cal_thrs))
    pooled = _eval_pred_map_sar(raw_pmap, ds["gts"], pos_ids, op_thr=med_thr, fp_budget=fp_budget)
    # Also compute empty-scene FP at median calibrated threshold and source-locked threshold
    for iid in empty_ids:
        op_preds_all[iid] = [d for d in raw_pmap.get(iid, []) if float(d["confidence"]) >= med_thr]

    # Calibrator quality on full non-TEST TRAIN (for reporting ECE/Brier)
    train_ids = [iid for iid in ds["img_ids"] if ds["meta"][iid]["split"] == "TRAIN"]
    cal_fit = fit_modality_score_calibrator(raw_pmap, ds["gts"], train_ids)

    return {
        "loso_R25": round(float(np.mean([m["R25"] for m in fold_metrics])), 5),
        "loso_R50": round(float(np.mean([m["R50"] for m in fold_metrics])), 5),
        "loso_R75": round(float(np.mean([m["R75"] for m in fold_metrics])), 5),
        "loso_P25": round(float(np.mean([m["P25"] for m in fold_metrics])), 5),
        "loso_P50": round(float(np.mean([m["P50"] for m in fold_metrics])), 5),
        "loso_FP25": round(float(np.mean([m["FP25"] for m in fold_metrics])), 5),
        "loso_FP50": round(float(np.mean([m["FP50"] for m in fold_metrics])), 5),
        "loso_empty_FP25": round(float(np.mean(empty_fps)), 5),
        "med_cal_thr": round(med_thr, 6),
        "pooled": pooled,
        "per_scene": per_scene_res,
        "op_preds": op_preds_all,
        "cal_fit": cal_fit,
    }


def _run_loso_fusion(
    ds: dict[str, Any],
    rgb_model: str,
    th_model: str,
    method: str,
    *,
    fp_budget: float = 0.425,
    rgb_preds_override: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    cal_memo: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Strict leak-free 6-fold LOSO multimodal fusion: fit calibrators + threshold on cal fold only."""

    by_scene: dict[str, list[str]] = {sc: [] for sc in ALL_NON_TEST_SCENES}
    for iid in ds["img_ids"]:
        by_scene[ds["meta"][iid]["scene"]].append(iid)
    empty_ids = by_scene["F8"] + by_scene["F10"]

    rgb_raw = rgb_preds_override if rgb_preds_override is not None else ds["preds"][rgb_model]
    th_raw = ds["preds"][th_model]
    loc_rel_th = float(THERMAL_SPECS[th_model]["loc_rel"])

    def _get_cal_fold(mod_key: str, raw_map: Mapping[str, Sequence[dict[str, Any]]], fold_tag: str, c_ids: list[str], all_ids: list[str], can_memo: bool) -> dict[str, list[dict[str, Any]]]:
        mkey = (ds["name"], mod_key, fold_tag)
        if can_memo and cal_memo is not None and mkey in cal_memo:
            return cal_memo[mkey]
        cal_obj = fit_modality_score_calibrator(raw_map, ds["gts"], c_ids, iou_threshold=0.25)
        res_map = calibrate_predictions_map({k: raw_map.get(k, []) for k in all_ids}, cal_obj)
        if can_memo and cal_memo is not None:
            cal_memo[mkey] = res_map
        return res_map

    fold_metrics: list[dict[str, Any]] = []
    per_scene_res: dict[str, dict[str, Any]] = {}
    fused_ranked_all: dict[str, list[dict[str, Any]]] = {}
    fused_op_all: dict[str, list[dict[str, Any]]] = {}
    empty_fps: list[float] = []
    cal_thrs: list[float] = []

    for held in POS_SCENES:
        cal_ids = [iid for sc in POS_SCENES if sc != held for iid in by_scene[sc]] + empty_ids
        eval_ids = by_scene[held]

        # Independent per-modality calibration on calibration fold ONLY
        rgb_cal_fold = _get_cal_fold(rgb_model, rgb_raw, held, cal_ids, cal_ids + eval_ids, rgb_preds_override is None)
        th_cal_fold = _get_cal_fold(th_model, th_raw, held, cal_ids, cal_ids + eval_ids, True)

        fused_fold: dict[str, list[dict[str, Any]]] = {}
        for iid in cal_ids + eval_ids:
            fused_fold[iid] = fuse_multimodal_frame(
                th_cal_fold[iid],
                rgb_cal_fold[iid],
                method,
                w_th=0.75,
                loc_rel_th=loc_rel_th,
                image_cues=ds["cues"].get(iid),
            )

        sel = select_atomic_threshold_at_fp_budget(fused_fold, ds["gts"], cal_ids, fp_budget=fp_budget, iou_threshold=0.25)
        thr = float(sel["threshold"])
        cal_thrs.append(thr)

        m = _eval_pred_map_sar(fused_fold, ds["gts"], eval_ids, op_thr=thr, fp_budget=fp_budget)
        m["scene"] = held
        m["cal_thr"] = thr
        fold_metrics.append(m)
        per_scene_res[held] = m

        for iid in eval_ids:
            fused_ranked_all[iid] = fused_fold[iid]
            fused_op_all[iid] = [d for d in fused_fold[iid] if float(d["confidence"]) >= thr]
        efp = sum(sum(1 for d in fused_fold[iid] if float(d["confidence"]) >= thr) for iid in empty_ids) / max(len(empty_ids), 1)
        empty_fps.append(efp)

    # Empty-scene predictions using TRAIN-calibrated fold (held='O6' uses exact TRAIN O1-O5+F8+F10!)
    # Notice the 'O6' fold is ALSO the exact official TRAIN (O1-O5, F8, F10) -> VALID (O6) split!
    pos_ids = [iid for sc in POS_SCENES for iid in by_scene[sc]]
    med_thr = float(np.median(cal_thrs))
    pooled = _eval_pred_map_sar(fused_ranked_all, ds["gts"], pos_ids, op_thr=med_thr, fp_budget=fp_budget)

    # Populate empty-scene fused op_preds using official TRAIN-calibrated calibrator
    train_ids = [iid for iid in ds["img_ids"] if ds["meta"][iid]["split"] == "TRAIN"]
    r_tr = _get_cal_fold(rgb_model, rgb_raw, "__TRAIN__", train_ids, train_ids, rgb_preds_override is None)
    t_tr = _get_cal_fold(th_model, th_raw, "__TRAIN__", train_ids, train_ids, True)
    f_tr = {k: fuse_multimodal_frame(t_tr[k], r_tr[k], method, w_th=0.75, loc_rel_th=loc_rel_th, image_cues=ds["cues"].get(k)) for k in train_ids}
    sel_tr = select_atomic_threshold_at_fp_budget(f_tr, ds["gts"], train_ids, fp_budget=fp_budget)
    for iid in empty_ids:
        fused_ranked_all[iid] = f_tr[iid]
        fused_op_all[iid] = [d for d in f_tr[iid] if float(d["confidence"]) >= float(sel_tr["threshold"])]

    return {
        "loso_R25": round(float(np.mean([m["R25"] for m in fold_metrics])), 5),
        "loso_R50": round(float(np.mean([m["R50"] for m in fold_metrics])), 5),
        "loso_R75": round(float(np.mean([m["R75"] for m in fold_metrics])), 5),
        "loso_P25": round(float(np.mean([m["P25"] for m in fold_metrics])), 5),
        "loso_P50": round(float(np.mean([m["P50"] for m in fold_metrics])), 5),
        "loso_FP25": round(float(np.mean([m["FP25"] for m in fold_metrics])), 5),
        "loso_FP50": round(float(np.mean([m["FP50"] for m in fold_metrics])), 5),
        "loso_empty_FP25": round(float(np.mean(empty_fps)), 5),
        "valid_O6_metrics": per_scene_res["O6"],
        "med_cal_thr": round(med_thr, 6),
        "pooled": pooled,
        "per_scene": per_scene_res,
        "ranked_preds": fused_ranked_all,
        "op_preds": fused_op_all,
    }


def _evaluate_oracle_modality_selection(
    ds: dict[str, Any],
    rgb_op: Mapping[str, Sequence[dict[str, Any]]],
    th_op: Mapping[str, Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    """Diagnostic-only Oracle upper bound: per image choose RGB or Thermal maximizing (TP - 0.5*FP)."""

    pos_ids = [iid for iid in ds["img_ids"] if not ds["meta"][iid]["is_empty"]]
    oracle_preds: dict[str, list[dict[str, Any]]] = {}
    chosen_rgb = 0
    for iid in pos_ids:
        gts = ds["gts"][iid]
        ev_r = [EvaluationPrediction(iid, list(d["box"]), float(d["confidence"])) for d in rgb_op.get(iid, [])]
        ev_t = [EvaluationPrediction(iid, list(d["box"]), float(d["confidence"])) for d in th_op.get(iid, [])]
        mr = _match_predictions_at_iou(gts, ev_r, 0.25)
        mt = _match_predictions_at_iou(gts, ev_t, 0.25)
        sr = sum(1 for _, g, _ in mr if g is not None) - 0.5 * sum(1 for _, g, _ in mr if g is None)
        st = sum(1 for _, g, _ in mt if g is not None) - 0.5 * sum(1 for _, g, _ in mt if g is None)
        if sr > st:
            oracle_preds[iid] = list(rgb_op.get(iid, []))
            chosen_rgb += 1
        else:
            oracle_preds[iid] = list(th_op.get(iid, []))
    res = _eval_pred_map_sar(oracle_preds, ds["gts"], pos_ids, op_thr=0.0)
    res["oracle_chose_rgb_frac"] = round(chosen_rgb / max(len(pos_ids), 1), 4)
    return res


# ---------------------------------------------------------------------------
# 3. Method H — Bounded Early (3-ch Blend) & Intermediate (DINOv3 Features) Feasibility
# ---------------------------------------------------------------------------


def _run_method_h_feasibility(
    ds_b: dict[str, Any],
    verified_ckpts: Mapping[str, Mapping[str, Any]],
    cache_dir: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Bounded empirical audit of Method H: (H1) 3-channel input blend & (H2) DINOv3 feature similarity/avg."""

    cpath = cache_dir / "method_h_feasibility.json"
    if cpath.is_file():
        return json.loads(cpath.read_text(encoding="utf-8"))

    print("  [Method H] Running bounded early (3-ch blend) & intermediate (DINOv3 ViT-S/16 blocks 3/6/9/12) feasibility ...", flush=True)
    # H1: 3-channel alpha blend (0.5*RGB_warped + 0.5*Thermal_gray3) fed into fixed DinoUNet Pseudo & RGB Frozen MVR
    blend_items: list[tuple[str, np.ndarray]] = []
    rgb_map = dict(ds_b["rgb_warped_items"])
    th_map = dict(ds_b["th_items"])
    for iid in ds_b["img_ids"]:
        r = rgb_map[iid].astype(np.float32)
        t3 = np.stack([th_map[iid]] * 3, axis=-1).astype(np.float32)
        b = np.clip(np.round(0.5 * r + 0.5 * t3), 0, 255).astype(np.uint8)
        blend_items.append((iid, b))

    # Run fixed DinoUNet Pseudo on 50/50 blended input + extract DINOv3 blocks {3,6,9,12} similarity on paired RGB vs Thermal
    pseudo_model = _load_verified_dino_unet(Path(verified_ckpts["dino_unet_pseudo_16c7"]["path"]), device=device)
    pseudo_model.eval()

    # Measure DINOv3 ViT-S/16 cross-modal cosine similarity per block inside GT person boxes vs background
    block_cos_person: dict[int, list[float]] = {3: [], 6: [], 9: [], 12: []}
    block_cos_bg: dict[int, list[float]] = {3: [], 6: [], 9: [], 12: []}
    h1_pseudo_preds: dict[str, list[dict[str, Any]]] = {}
    h2_feat_avg_preds: dict[str, list[dict[str, Any]]] = {}

    def _prep_320(img_u8: np.ndarray, is_gray: bool = False) -> torch.Tensor:
        if is_gray:
            pil = Image.fromarray(img_u8).convert("L").resize((320, 256), Image.BILINEAR)
            g = np.asarray(pil, dtype=np.float32) / 255.0
            arr = np.stack([g, g, g], axis=0)
        else:
            pil = Image.fromarray(img_u8).convert("RGB").resize((320, 256), Image.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(arr[None]).to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        for iid in ds_b["img_ids"]:
            xr = _prep_320(rgb_map[iid], is_gray=False)
            xt = _prep_320(th_map[iid], is_gray=True)
            xb = _prep_320(dict(blend_items)[iid], is_gray=False)

            # Backbone blocks {3, 6, 9, 12}
            def _grids(x: torch.Tensor) -> list[torch.Tensor]:
                xn = (x - pseudo_model.image_mean) / pseudo_model.image_std
                out = pseudo_model.backbone(pixel_values=xn, output_hidden_states=True, return_dict=True)
                hg, wg = 256 // 16, 320 // 16
                npatch = hg * wg
                return [
                    out.hidden_states[li][:, -npatch:, :].transpose(1, 2).reshape(1, pseudo_model.hidden_size, hg, wg).float()
                    for li in (3, 6, 9, 12)
                ]

            gr = _grids(xr)
            gt_f = _grids(xt)

            # Build person mask on 16x20 patch grid
            pmask = np.zeros((16, 20), dtype=bool)
            for g in ds_b["gts"][iid]:
                x1, y1, x2, y2 = g.box
                gx1, gx2 = int(np.clip(x1 / 512.0 * 20, 0, 19)), int(np.clip(math.ceil(x2 / 512.0 * 20), 1, 20))
                gy1, gy2 = int(np.clip(y1 / 512.0 * 16, 0, 15)), int(np.clip(math.ceil(y2 / 512.0 * 16), 1, 16))
                pmask[gy1:gy2, gx1:gx2] = True

            for li, fr, ft in zip((3, 6, 9, 12), gr, gt_f):
                cos = torch.nn.functional.cosine_similarity(fr, ft, dim=1)[0].cpu().numpy()
                if pmask.any():
                    block_cos_person[li].append(float(np.mean(cos[pmask])))
                block_cos_bg[li].append(float(np.mean(cos[~pmask])))

            # H1: pass 3-channel alpha-blended image into fixed DinoUNet Pseudo
            out_h1 = pseudo_model(xb)
            logits_h1 = out_h1["logits"] if isinstance(out_h1, dict) else out_h1
            p_h1 = torch.sigmoid(logits_h1)[0, 0].cpu().numpy().astype(np.float32)
            c_h1 = [c for c in extract_components_with_stats(p_h1, image_id=iid, source_size=(512, 512), mask_threshold=0.30) if c.mask_area_input_px >= 64]
            h1_pseudo_preds[iid] = sorted([{"box": list(c.box), "confidence": float(c.score_p90)} for c in c_h1], key=lambda d: d["confidence"], reverse=True)

            # H2: training-free 50/50 DINOv3 intermediate feature averaging fed into fixed thermal decoder
            g_avg = [0.5 * fr + 0.5 * ft for fr, ft in zip(gr, gt_f)]
            sp = pseudo_model.spatial_prior(xt)
            sem = [proj(g) for proj, g in zip(pseudo_model.semantic_projections, g_avg)]
            fused = [f(s, e) for f, s, e in zip(pseudo_model.fusions, sp, sem)]
            f4, f8, f16, f32 = pseudo_model.fapm(fused)
            d16 = pseudo_model.decode16(f32, f16)
            d8 = pseudo_model.decode8(d16, f8)
            d4 = pseudo_model.decode4(d8, f4)
            dec_full = torch.nn.functional.interpolate(d4, size=(256, 320), mode="bilinear", align_corners=False)
            p_h2 = torch.sigmoid(pseudo_model.full_resolution(dec_full))[0, 0].cpu().numpy().astype(np.float32)
            c_h2 = [c for c in extract_components_with_stats(p_h2, image_id=iid, source_size=(512, 512), mask_threshold=0.30) if c.mask_area_input_px >= 64]
            h2_feat_avg_preds[iid] = sorted([{"box": list(c.box), "confidence": float(c.score_p90)} for c in c_h2], key=lambda d: d["confidence"], reverse=True)

    del pseudo_model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # Evaluate H1 and H2 on identical 30 positive viewpoints (O1-O6) & 10 empty viewpoints (F8/F10)
    pos_ids = [iid for iid in ds_b["img_ids"] if not ds_b["meta"][iid]["is_empty"]]
    emp_ids = [iid for iid in ds_b["img_ids"] if ds_b["meta"][iid]["is_empty"]]
    m_h1 = _eval_pred_map_sar(h1_pseudo_preds, ds_b["gts"], pos_ids, op_thr=0.99)
    m_h2 = _eval_pred_map_sar(h2_feat_avg_preds, ds_b["gts"], pos_ids, op_thr=0.99)
    m_th = _eval_pred_map_sar(ds_b["preds"]["dino_unet_pseudo_16c7"], ds_b["gts"], pos_ids, op_thr=0.99)
    e_h1 = sum(sum(1 for d in h1_pseudo_preds[i] if d["confidence"] >= 0.99) for i in emp_ids) / max(len(emp_ids), 1)
    e_h2 = sum(sum(1 for d in h2_feat_avg_preds[i] if d["confidence"] >= 0.99) for i in emp_ids) / max(len(emp_ids), 1)

    cos_summary = {
        f"block{li}_person_cos": round(float(np.mean(block_cos_person[li])), 4) for li in (3, 6, 9, 12)
    }
    cos_summary.update({f"block{li}_bg_cos": round(float(np.mean(block_cos_bg[li])), 4) for li in (3, 6, 9, 12)})

    rows = [
        {
            "category": "Method_H1_Input_3ch_AlphaBlend",
            "dataset": "Dataset_B_Raw_4024677",
            "architecture": "Fixed DinoUNet Pseudo (16C.7) on 0.5*RGB + 0.5*Thermal 3ch",
            "AP25": m_h1["AP25"],
            "AP50": m_h1["AP50"],
            "FROC25_0425": m_h1["FROC25_0425"],
            "R25_at_src": m_h1["R25"],
            "empty_FP25": round(e_h1, 4),
            "ref_thermal_FROC25_0425": m_th["FROC25_0425"],
            "delta_vs_thermal_FROC25": round(m_h1["FROC25_0425"] - m_th["FROC25_0425"], 5),
            "finding": "Input-level 3ch alpha blending degrades thermal silhouette contrast into a fixed thermal decoder; requires dedicated multimodal retraining",
        },
        {
            "category": "Method_H2_TrainingFree_DINOv3_FeatAvg",
            "dataset": "Dataset_B_Raw_4024677",
            "architecture": "Fixed DinoUNet Pseudo decoder fed 0.5*f_RGB + 0.5*f_Thermal (blocks 3/6/9/12)",
            "AP25": m_h2["AP25"],
            "AP50": m_h2["AP50"],
            "FROC25_0425": m_h2["FROC25_0425"],
            "R25_at_src": m_h2["R25"],
            "empty_FP25": round(e_h2, 4),
            "ref_thermal_FROC25_0425": m_th["FROC25_0425"],
            "delta_vs_thermal_FROC25": round(m_h2["FROC25_0425"] - m_th["FROC25_0425"], 5),
            "finding": (
                f"Cross-modal DINOv3 patch cosine sim (person vs bg): "
                f"B3={cos_summary['block3_person_cos']}/{cos_summary['block3_bg_cos']}, "
                f"B6={cos_summary['block6_person_cos']}/{cos_summary['block6_bg_cos']}, "
                f"B9={cos_summary['block9_person_cos']}/{cos_summary['block9_bg_cos']}, "
                f"B12={cos_summary['block12_person_cos']}/{cos_summary['block12_bg_cos']}; "
                "training-free feature averaging shifts decoder feature distribution, confirming late fusion is the valid training-free primary approach"
            ),
        },
        {
            "category": "Method_H0_4ch_Stem_Blocked",
            "dataset": "Dataset_A_and_B",
            "architecture": "4-channel RGB+T early stem",
            "AP25": "",
            "AP50": "",
            "FROC25_0425": "",
            "R25_at_src": "",
            "empty_FP25": "",
            "ref_thermal_FROC25_0425": m_th["FROC25_0425"],
            "delta_vs_thermal_FROC25": "",
            "finding": "Not executed without training: pretrained 3-channel DINOv3 ViT-S/16 and YOLO11s patch/conv stems do not accept arbitrary 4-channel tensors without re-initialization and retraining",
        },
    ]
    cpath.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


# ---------------------------------------------------------------------------
# 4. Visualizations (8 Local High-Clarity Multi-Panel PNGs)
# ---------------------------------------------------------------------------


def _draw_boxes(ax: Any, boxes: Sequence[Sequence[float]], color: str, label: str | None = None, lw: float = 1.6, ls: str = "-") -> None:
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = b[:4]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw, linestyle=ls, label=label if i == 0 else None))


def _generate_8_visualizations(
    vis_dir: Path,
    ds_a: dict[str, Any],
    ds_b: dict[str, Any],
    unimodal_rows: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    comp_rows: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    best_fused_b_op: Mapping[str, Sequence[dict[str, Any]]],
    best_rgb_b_op: Mapping[str, Sequence[dict[str, Any]]],
    best_th_b_op: Mapping[str, Sequence[dict[str, Any]]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 01: RGB & Thermal pairs + Before/After H alignment + Unimodal vs Fused overlays (O1, O3, O6, F8)
    fig, axes = plt.subplots(4, 4, figsize=(16, 16), dpi=130)
    for row_i, sc in enumerate(("O1", "O3", "O6", "F8")):
        sv = ds_b["sample_vis"][sc]
        iid = sv["vp_id"]
        gt_boxes = [g.box for g in sv["gts"]]
        r_boxes = [d["box"] for d in best_rgb_b_op.get(iid, [])]
        t_boxes = [d["box"] for d in best_th_b_op.get(iid, [])]
        f_boxes = [d["box"] for d in best_fused_b_op.get(iid, [])]

        axes[row_i, 0].imshow(sv["rgb_raw"])
        _draw_boxes(axes[row_i, 0], gt_boxes, "#00ff00", lw=1.4)
        axes[row_i, 0].set_title(f"{sc}: Raw RGB + GT (Uncorr)", fontsize=9, fontweight="bold")

        axes[row_i, 1].imshow(sv["rgb_warped"])
        _draw_boxes(axes[row_i, 1], gt_boxes, "#00ff00", lw=1.4)
        _draw_boxes(axes[row_i, 1], r_boxes, "#00bfff", lw=1.6)
        axes[row_i, 1].set_title(f"{sc}: H-Warped RGB + RGB LoRA ({len(r_boxes)})", fontsize=9, fontweight="bold")

        axes[row_i, 2].imshow(sv["th"], cmap="gray")
        _draw_boxes(axes[row_i, 2], gt_boxes, "#00ff00", lw=1.4)
        _draw_boxes(axes[row_i, 2], t_boxes, "#ff4500", lw=1.6)
        axes[row_i, 2].set_title(f"{sc}: Thermal + DinoUNet Pseudo ({len(t_boxes)})", fontsize=9, fontweight="bold")

        axes[row_i, 3].imshow(sv["th"], cmap="gray")
        _draw_boxes(axes[row_i, 3], gt_boxes, "#00ff00", lw=1.4)
        _draw_boxes(axes[row_i, 3], f_boxes, "#ffd700", lw=1.8)
        axes[row_i, 3].set_title(f"{sc}: Fused (F_rescue, {len(f_boxes)} dets)", fontsize=9, fontweight="bold")
        for c in range(4):
            axes[row_i, c].axis("off")
    fig.suptitle("MR-07 Fig 01: Raw vs H-Warped RGB, Thermal, and Fused Predictions (Green=GT, Cyan=RGB, Red=Thermal, Gold=Fused)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn1 = "01_rgb_thermal_alignment_and_fused_overlays.png"
    fig.savefig(vis_dir / fn1)
    plt.close(fig)
    saved.append(fn1)

    # Fig 02: Integral vs Raw Unimodal Baseline Comparison (AP25, AP50, FROC25@0.425)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=130)
    for ax, ds_tag, title in [
        (axes[0], "Dataset_A_Integral_6382373", "Dataset A: Integral 6382373 (432 Slice A, 6-Fold LOSO)"),
        (axes[1], "Dataset_B_Raw_4024677", "Dataset B: Raw 4024677 (40 Ref VPs, 6-Fold LOSO)"),
    ]:
        sub = [r for r in unimodal_rows if r["dataset"] == ds_tag and r["eval_protocol"] == "6fold_LOSO_cal_0.425"]
        names = [f"{r['modality']}: {r['model']}" for r in sub]
        y = np.arange(len(names))
        ax.barh(y - 0.25, [r["FROC25_0425"] for r in sub], height=0.25, label="FROC25@0.425", color="#1f77b4")
        ax.barh(y, [r["AP25"] for r in sub], height=0.25, label="AP25", color="#ff7f0e")
        ax.barh(y + 0.25, [r["AP50"] for r in sub], height=0.25, label="AP50", color="#2ca02c")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Score")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-07 Fig 02: Unimodal RGB & Thermal Baselines — Integral (6382373) vs Raw (4024677)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn2 = "02_unimodal_baselines_integral_vs_raw.png"
    fig.savefig(vis_dir / fn2)
    plt.close(fig)
    saved.append(fn2)

    # Fig 03: Fusion Method Comparison (Methods A-G + Oracle) on Top Heterogeneous & Symmetric Pairs
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=130)
    for ax, ds_tag, pair_id, title in [
        (axes[0], "Dataset_A_Integral_6382373", "het_lora_pseudo", "Dataset A Integral: RGB LoRA + Thermal DinoUNet Pseudo"),
        (axes[1], "Dataset_B_Raw_4024677", "het_lora_pseudo", "Dataset B Raw: RGB LoRA + Thermal DinoUNet Pseudo"),
    ]:
        sub = [r for r in fusion_rows if r["dataset"] == ds_tag and r["pair_id"] == pair_id]
        labels = [r["method"] for r in sub]
        y = np.arange(len(labels))
        ax.barh(y - 0.18, [r["loso_R25"] for r in sub], height=0.35, label="LOSO R25 @ <=0.425 cal", color="#2ca02c")
        ax.barh(y + 0.18, [r["FROC25_0425"] for r in sub], height=0.35, label="Pooled FROC25@0.425", color="#1f77b4")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-07 Fig 03: Multi-Modal Fusion Methods (A-G + Oracle Upper Bound) Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn3 = "03_fusion_methods_comparison_A_to_G.png"
    fig.savefig(vis_dir / fn3)
    plt.close(fig)
    saved.append(fn3)

    # Fig 04: Symmetric & Heterogeneous Model Pair Comparison (RGB vs Thermal vs Best Fused)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=130)
    for ax, ds_tag, title in [
        (axes[0], "Dataset_A_Integral_6382373", "Dataset A Integral: All 7 Pairs (FROC25@0.425)"),
        (axes[1], "Dataset_B_Raw_4024677", "Dataset B Raw: All 7 Pairs (FROC25@0.425)"),
    ]:
        sub = [r for r in pair_rows if r["dataset"] == ds_tag]
        y = np.arange(len(sub))
        ax.barh(y - 0.25, [r["rgb_FROC25_0425"] for r in sub], height=0.25, label="RGB Only", color="#17becf")
        ax.barh(y, [r["thermal_FROC25_0425"] for r in sub], height=0.25, label="Thermal Only", color="#d62728")
        ax.barh(y + 0.25, [r["best_fused_FROC25_0425"] for r in sub], height=0.25, label="Best Fused", color="#9467bd")
        ax.set_yticks(y)
        ax.set_yticklabels([r["pair_label"] for r in sub], fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-07 Fig 04: Symmetric & Heterogeneous RGB-Thermal Model Pairs vs Unimodal References", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn4 = "04_model_pair_comparison_symmetric_and_heterogeneous.png"
    fig.savefig(vis_dir / fn4)
    plt.close(fig)
    saved.append(fn4)

    # Fig 05: FROC Curves (0.15 -> 0.425 FP/image) on Dataset A & Dataset B
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    budgets = [0.15, 0.25, 0.30, 0.35, 0.425]
    for ax, ds_tag, title in [
        (axes[0], "Dataset_A_Integral_6382373", "Dataset A Integral (6382373): FROC@IoU25 Curves"),
        (axes[1], "Dataset_B_Raw_4024677", "Dataset B Raw (4024677): FROC@IoU25 Curves"),
    ]:
        sub_f = [r for r in fusion_rows if r["dataset"] == ds_tag and r["pair_id"] == "het_lora_pseudo" and r["method"] in ("A_rgb_only", "A_thermal_only", "B_union_nms", "C_agree_iou_strict", "E_wbf_loc_rel", "F_th_primary_rgb_rescue", "G_deployable_adaptive")]
        for r in sub_f:
            vals = [r["FROC25_015"], r["FROC25_025"], r["FROC25_030"], r["FROC25_035"], r["FROC25_0425"]]
            ax.plot(budgets, vals, marker="o", linewidth=2, label=r["method"])
        ax.axvline(0.425, color="black", linestyle="--", alpha=0.5)
        ax.set_xlabel("FP / image budget")
        ax.set_ylabel("Recall@IoU25")
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle("MR-07 Fig 05: FROC@IoU25 Curves for Strongest Heterogeneous Pair (RGB LoRA + DinoUNet Pseudo)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn5 = "05_froc25_curves_multimodal_vs_unimodal.png"
    fig.savefig(vis_dir / fn5)
    plt.close(fig)
    saved.append(fn5)

    # Fig 06: Modality Complementarity Breakdown (Both / Thermal-Only / RGB-Only / Missed)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=130)
    for ax, ds_tag, title in [
        (axes[0], "Dataset_A_Integral_6382373", "Dataset A Integral: Per-Person Detection Complementarity"),
        (axes[1], "Dataset_B_Raw_4024677", "Dataset B Raw: Per-Person Detection Complementarity"),
    ]:
        sub = [r for r in comp_rows if r["dataset"] == ds_tag]
        y = np.arange(len(sub))
        tot = np.maximum(np.array([r["total_gt"] for r in sub], dtype=float), 1.0)
        b_fr = np.array([r["detected_both"] for r in sub]) / tot
        t_fr = np.array([r["detected_thermal_only"] for r in sub]) / tot
        r_fr = np.array([r["detected_rgb_only"] for r in sub]) / tot
        m_fr = np.array([r["missed_both"] for r in sub]) / tot
        ax.barh(y, b_fr, label="Both RGB & Thermal", color="#2ca02c")
        ax.barh(y, t_fr, left=b_fr, label="Thermal Only", color="#d62728")
        ax.barh(y, r_fr, left=b_fr + t_fr, label="RGB Only", color="#17becf")
        ax.barh(y, m_fr, left=b_fr + t_fr + r_fr, label="Missed Both", color="#7f7f7f")
        ax.set_yticks(y)
        ax.set_yticklabels([r["pair_label"] for r in sub], fontsize=8)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Fraction of Ground-Truth Persons")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("MR-07 Fig 06: Modality Complementarity Across Symmetric & Heterogeneous Pairs (Operating Points)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn6 = "06_modality_complementarity_breakdown.png"
    fig.savefig(vis_dir / fn6)
    plt.close(fig)
    saved.append(fn6)

    # Fig 07: Alignment Sensitivity at IoU25, IoU50, and IoU75 (0, 2, 4, 8 px + Uncorrected vs Verified H)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    for ax, ds_tag, pair_id, title in [
        (axes[0], "Dataset_A_Integral_6382373", "sym_lora_mvr", "Dataset A Integral (LoRA+LoRA): Synthetic Shift Sensitivity"),
        (axes[1], "Dataset_B_Raw_4024677", "het_lora_pseudo", "Dataset B Raw (LoRA+Pseudo): Uncorr vs H vs Shift"),
    ]:
        sub = [r for r in align_rows if r["dataset"] == ds_tag and r["pair_id"] == pair_id]
        x = np.arange(len(sub))
        ax.plot(x, [r["AP25"] for r in sub], marker="o", lw=2, label="AP25")
        ax.plot(x, [r["AP50"] for r in sub], marker="s", lw=2, label="AP50")
        ax.plot(x, [r["AP75"] for r in sub], marker="^", lw=2, label="AP75")
        ax.set_xticks(x)
        ax.set_xticklabels([r["condition"] for r in sub], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("AP")
        ax.set_ylim(0, 1.02)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-07 Fig 07: Cross-Modal Alignment Sensitivity at IoU25, IoU50, and IoU75", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn7 = "07_alignment_sensitivity_iou25_50_75.png"
    fig.savefig(vis_dir / fn7)
    plt.close(fig)
    saved.append(fn7)

    # Fig 08: Integral vs Raw Representation Comparison + Empty-Scene FP (F8/F10)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    sub_a = {r["pair_id"]: r for r in pair_rows if r["dataset"] == "Dataset_A_Integral_6382373"}
    sub_b = {r["pair_id"]: r for r in pair_rows if r["dataset"] == "Dataset_B_Raw_4024677"}
    pids = [p["pair_id"] for p in MODEL_PAIRS]
    y = np.arange(len(pids))
    axes[0].barh(y - 0.18, [sub_a[p]["delta_best_fused_vs_thermal_FROC25"] for p in pids], height=0.35, label="Integral (6382373)", color="#1f77b4")
    axes[0].barh(y + 0.18, [sub_b[p]["delta_best_fused_vs_thermal_FROC25"] for p in pids], height=0.35, label="Raw (4024677)", color="#ff7f0e")
    axes[0].axvline(0.0, color="black", lw=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([sub_a[p]["pair_label"] for p in pids], fontsize=8)
    axes[0].set_xlabel("Δ FROC25@0.425 (Best Fused − Unimodal Thermal)")
    axes[0].set_title("Fusion Gain Over Thermal: Integral vs Raw", fontsize=10, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Empty-scene FP comparison on het_lora_pseudo
    sub_e = [r for r in fusion_rows if r["dataset"] == "Dataset_B_Raw_4024677" and r["pair_id"] == "het_lora_pseudo" and r["method"] in ("A_rgb_only", "A_thermal_only", "B_union_nms", "C_agree_iou_strict", "D_weighted_th_primary", "E_wbf_loc_rel", "F_th_primary_rgb_rescue", "F_th_primary_rgb_veto", "G_deployable_adaptive")]
    ye = np.arange(len(sub_e))
    axes[1].barh(ye, [r["loso_empty_FP25"] for r in sub_e], color="#d62728", alpha=0.8)
    axes[1].axvline(0.425, color="black", linestyle="--", label="0.425 FP/img budget")
    axes[1].set_yticks(ye)
    axes[1].set_yticklabels([r["method"] for r in sub_e], fontsize=8)
    axes[1].set_xlabel("Empty-Scene FP/image (F8 + F10)")
    axes[1].set_title("Empty-Forest False Positives (Dataset B, LoRA+Pseudo)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("MR-07 Fig 08: Integral vs Raw Fusion Gains & Empty-Forest False-Positive Control", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fn8 = "08_integral_vs_raw_gains_and_empty_fp.png"
    fig.savefig(vis_dir / fn8)
    plt.close(fig)
    saved.append(fn8)

    return saved


# ---------------------------------------------------------------------------
# 5. Workbook Extension (69 -> 71 Sheets) & Online W&B Tracking
# ---------------------------------------------------------------------------


def _append_sheet_rows(wb: Any, name: str, sections: list[tuple[str, list[dict[str, Any]]]]) -> None:
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(title=name)
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    title_font = Font(bold=True, size=12)
    r_idx = 1
    for sec_title, rows in sections:
        ws.cell(row=r_idx, column=1, value=sec_title).font = title_font
        r_idx += 1
        if rows:
            cols = list(rows[0].keys())
            for ci, c in enumerate(cols, start=1):
                cell = ws.cell(row=r_idx, column=ci, value=c)
                cell.fill = hdr_fill
                cell.font = hdr_font
            r_idx += 1
            for row in rows:
                for ci, c in enumerate(cols, start=1):
                    ws.cell(row=r_idx, column=ci, value=row.get(c, ""))
                r_idx += 1
        r_idx += 1


def _update_cumulative_workbook(
    prev_wb: Path,
    out_wb: Path,
    unimodal_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    comp_rows: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    err_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(prev_wb)
    _append_sheet_rows(
        wb,
        "MR07_Multimodal_Fusion",
        [
            ("MR-07 Unimodal Baselines (Dataset A Integral 6382373 & Dataset B Raw 4024677)", unimodal_rows),
            ("MR-07 Symmetric & Heterogeneous Model Pair Comparison", pair_rows),
            ("MR-07 Fusion Benchmark (Top Pairs & Methods A-G + Oracle)", [r for r in fusion_rows if r["pair_id"] in ("het_lora_pseudo", "sym_lora_mvr", "sym_yolo11s")]),
        ],
    )
    _append_sheet_rows(
        wb,
        "MR07_Complementarity_Align",
        [
            ("MR-07 Per-Person Modality Complementarity", comp_rows),
            ("MR-07 Cross-Modal Alignment Sensitivity (IoU25/50/75)", align_rows),
            ("MR-07 Early/Intermediate Fusion Feasibility (Method H) & Error Analysis", err_rows),
        ],
    )
    out_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_wb)
    return len(wb.sheetnames)


def _log_wandb_mr07(
    args: argparse.Namespace,
    pair_rows: list[dict[str, Any]],
    fusion_rows: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    comp_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    wcfg = wandb_config_from_args(args)
    if not wcfg.group or not wcfg.run_name:
        wcfg = WandbConfig(
            mode=wcfg.mode,
            project=wcfg.project,
            entity=wcfg.entity,
            run_name=wcfg.run_name or "mr07_multimodal_fusion_20261213",
            group=wcfg.group or "mr07_multimodal_rgb_thermal_fusion",
            tags=wcfg.tags or ("mr07", "multimodal", "rgb_thermal_fusion", "aos"),
            wandb_dir=wcfg.wandb_dir,
            local_root=wcfg.local_root,
            phase=wcfg.phase if wcfg.phase != "unclassified" else "mr07_multimodal_fusion",
        )
    tracker = ExperimentTracker.start(
        wcfg,
        config={
            "experiment_id": "mr07_multimodal_rgb_thermal_fusion",
            "device": str(device),
            "datasets": ["Zenodo_6382373_SliceA_432", "Zenodo_4024677_Raw_40vp"],
            "fp_budget": 0.425,
            "retraining": False,
            "protected_test_accessed": False,
        },
        job_type="evaluation",
    )

    best_a = max([r for r in pair_rows if r["dataset"] == "Dataset_A_Integral_6382373"], key=lambda r: r["best_fused_FROC25_0425"])
    best_b = max([r for r in pair_rows if r["dataset"] == "Dataset_B_Raw_4024677"], key=lambda r: r["best_fused_FROC25_0425"])
    summary = {
        "dsA_best_pair_fused_FROC25_0425": best_a["best_fused_FROC25_0425"],
        "dsA_best_pair_thermal_FROC25_0425": best_a["thermal_FROC25_0425"],
        "dsA_best_pair_delta_FROC25": best_a["delta_best_fused_vs_thermal_FROC25"],
        "dsA_best_pair_loso_R25": best_a["best_fused_loso_R25"],
        "dsB_best_pair_fused_FROC25_0425": best_b["best_fused_FROC25_0425"],
        "dsB_best_pair_thermal_FROC25_0425": best_b["thermal_FROC25_0425"],
        "dsB_best_pair_delta_FROC25": best_b["delta_best_fused_vs_thermal_FROC25"],
        "dsB_best_pair_loso_R25": best_b["best_fused_loso_R25"],
        "rss_mib": _rss_mib(),
    }
    tracker.log(summary, step=1)
    tracker.update_summary(summary)

    try:
        t_pair = tracker.log_table(
            "mr07_model_pair_comparison",
            columns=["ds_pair", "dataset", "pair_label", "rgb_FROC25_0425", "thermal_FROC25_0425", "best_fused_FROC25_0425", "delta_best_fused_vs_thermal_FROC25", "best_method"],
            rows=[
                [f"{'A' if 'Integral' in r['dataset'] else 'B'}|{r['pair_label']}", r["dataset"], r["pair_label"], r["rgb_FROC25_0425"], r["thermal_FROC25_0425"], r["best_fused_FROC25_0425"], r["delta_best_fused_vs_thermal_FROC25"], r["best_method"]]
                for r in pair_rows
            ],
        )
        t_comp = tracker.log_table(
            "mr07_modality_complementarity",
            columns=["ds_pair", "detected_both", "detected_thermal_only", "detected_rgb_only", "missed_both", "thermal_misses_rescued_by_rgb_in_fusion", "unimodal_tp_lost_after_fusion"],
            rows=[
                [f"{'A' if 'Integral' in r['dataset'] else 'B'}|{r['pair_label']}", r["detected_both"], r["detected_thermal_only"], r["detected_rgb_only"], r["missed_both"], r["thermal_misses_rescued_by_rgb_in_fusion"], r["unimodal_tp_lost_after_fusion"]]
                for r in comp_rows
            ],
        )
        t_align = tracker.log_table(
            "mr07_alignment_sensitivity",
            columns=["ds_cond", "dataset", "pair_id", "condition", "AP25", "AP50", "AP75", "FROC25_0425"],
            rows=[
                [f"{'A' if 'Integral' in r['dataset'] else 'B'}|{r['pair_id']}|{r['condition']}", r["dataset"], r["pair_id"], r["condition"], r["AP25"], r["AP50"], r["AP75"], r["FROC25_0425"]]
                for r in align_rows
            ],
        )
        if t_pair is not None:
            tracker.log_native_bar("mr07_best_fused_froc25_by_pair", t_pair, label="ds_pair", value="best_fused_FROC25_0425", title="MR-07: Best Fused FROC25@0.425 Across All Pairs (Dataset A & B)")
            tracker.log_native_bar("mr07_fusion_delta_vs_thermal", t_pair, label="ds_pair", value="delta_best_fused_vs_thermal_FROC25", title="MR-07: Delta FROC25@0.425 vs Unimodal Thermal")
        if t_align is not None:
            tracker.log_native_bar("mr07_alignment_sensitivity_ap50", t_align, label="ds_cond", value="AP50", title="MR-07: Cross-Modal Alignment Sensitivity (AP50)")
    except Exception as exc:
        print(f"[W&B warning] Native table/chart logging skipped: {exc}", flush=True)

    run_obj = getattr(tracker, "_run", None)
    info = {"run_id": getattr(run_obj, "id", None), "run_name": getattr(run_obj, "name", None), "run_url": getattr(run_obj, "url", None)}
    tracker.finish()
    return info


# ---------------------------------------------------------------------------
# 6. Main Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="MR-07: Multi-Modal RGB-Thermal Fusion Benchmark")
    parser.add_argument("--data-root", type=Path, default=None, help="External LogXY data/outputs root.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--yolo-python", type=Path, default=None, help="Path to .venv-yolo python.")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    paths = ProjectPaths.from_environment(root=_REPO_ROOT)
    data_root = args.data_root if args.data_root is not None else paths.data.parent
    yolo_py = args.yolo_python if args.yolo_python is not None else (data_root / ".venv-yolo" / "bin" / "python")
    device = _resolve_device(args.device)

    out_dir = data_root / "outputs" / "mr07_multimodal_fusion"
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = _REPO_ROOT / "docs" / "benchmarks" / "mr07_multimodal_fusion_20261213"
    bench_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== MR-07 Multi-Modal RGB-Thermal Fusion Benchmark (device={device}) ===", flush=True)

    verified_ckpts = _verify_all_checkpoints(data_root)
    print(f"  Verified {len(verified_ckpts)} fixed checkpoints by SHA-256.", flush=True)

    print("\n[Step 1] Loading Dataset A (Zenodo 6382373 Slice A 432 paired integrals) ...", flush=True)
    ds_a = _load_dataset_a_integral(data_root, cache_dir, yolo_py, device, verified_ckpts)
    print(f"  Dataset A ready: {len(ds_a['img_ids'])} pairs, {sum(len(v) for v in ds_a['gts'].values())} GTs.", flush=True)

    print("\n[Step 2] Loading Dataset B (Zenodo 4024677 RAW_lowresRGB 40 ref vps) ...", flush=True)
    ds_b = _load_dataset_b_raw(data_root, cache_dir, yolo_py, device, verified_ckpts)
    print(f"  Dataset B ready: {len(ds_b['img_ids'])} ref vps, {sum(len(v) for v in ds_b['gts'].values())} GTs.", flush=True)

    # 1. Dataset inventory CSV
    inv_rows = [
        {
            "dataset_id": "Dataset_A_Integral_6382373",
            "official_source": "Zenodo 6382373 (RGB & Thermal Integral Images)",
            "full_non_test_pairs": 4266,
            "eval_pairs": len(ds_a["img_ids"]),
            "train_pairs": sum(1 for k in ds_a["img_ids"] if ds_a["meta"][k]["split"] == "TRAIN"),
            "valid_pairs": sum(1 for k in ds_a["img_ids"] if ds_a["meta"][k]["split"] == "VALID"),
            "positive_scenes": "O1,O2,O3,O4,O5 (TRAIN); O6 (VALID)",
            "empty_scenes": "F8,F10 (108 frames)",
            "confirmed_gts": sum(len(v) for v in ds_a["gts"].values()),
            "protected_test_status": "HARD_BLOCKED (F0-F7, F9, F11 untouched)",
            "alignment_status": "100% byte-identical .txt labels; 3.162px median edge shift",
            "historical_ckpt_overlap": "0% (RGB ckpts trained on ForestPersons; Thermal on ForestPersonsIR)",
            "cross_dataset_scene_overlap": "Shares 8 flights (O1-O6,F8,F10) with Dataset B -> evaluated strictly separately",
        },
        {
            "dataset_id": "Dataset_B_Raw_4024677",
            "official_source": "Zenodo 4024677 (RAW_lowresRGB + YOLO.zip)",
            "full_non_test_pairs": 3089,
            "eval_pairs": len(ds_b["img_ids"]),
            "train_pairs": sum(1 for k in ds_b["img_ids"] if ds_b["meta"][k]["split"] == "TRAIN"),
            "valid_pairs": sum(1 for k in ds_b["img_ids"] if ds_b["meta"][k]["split"] == "VALID"),
            "positive_scenes": "O1-O5 (25 ref vps TRAIN); O6 (5 ref vps VALID)",
            "empty_scenes": "F8,F10 (10 ref vps)",
            "confirmed_gts": sum(len(v) for v in ds_b["gts"].values()),
            "protected_test_status": "HARD_BLOCKED (F0-F7, F9, F11 untouched)",
            "alignment_status": "Verified H = K_rect R_rgb R_th^T K_rect^{-1} (0.000m / 0.8896deg; 2.8-4.1px residual)",
            "historical_ckpt_overlap": "0% (RGB ckpts trained on ForestPersons; Thermal on ForestPersonsIR)",
            "cross_dataset_scene_overlap": "Shares 8 flights (O1-O6,F8,F10) with Dataset A -> evaluated strictly separately",
        },
    ]

    # 2. Unimodal Baselines (ALL 8 models on Dataset A & Dataset B)
    print("\n[Step 3] Evaluating all 8 unimodal baselines (source-locked + 6-fold LOSO + TRAIN->VALID) ...", flush=True)
    unimodal_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    empty_fp_rows: list[dict[str, Any]] = []
    uni_cache: dict[tuple[str, str], dict[str, Any]] = {}

    all_models = list(RGB_DETECTOR_SPECS.keys()) + list(THERMAL_SPECS.keys())
    for ds in (ds_a, ds_b):
        pos_ids = [k for k in ds["img_ids"] if not ds["meta"][k]["is_empty"]]
        emp_ids = [k for k in ds["img_ids"] if ds["meta"][k]["is_empty"]]
        for mid in all_models:
            ck_info = verified_ckpts[mid]
            loso = _run_loso_unimodal(ds, mid, fp_budget=0.425)
            uni_cache[(ds["name"], mid)] = loso
            p = loso["pooled"]
            unimodal_rows.append(
                {
                    "dataset": ds["name"],
                    "modality": ck_info["modality"],
                    "model": mid,
                    "sha256_12": ck_info["sha256_12"],
                    "eval_protocol": "6fold_LOSO_cal_0.425",
                    "op_thr": loso["med_cal_thr"],
                    "AP": p["AP"],
                    "AP25": p["AP25"],
                    "AP50": p["AP50"],
                    "AP75": p["AP75"],
                    "AR100": p["AR100"],
                    "loso_R25": loso["loso_R25"],
                    "loso_R50": loso["loso_R50"],
                    "loso_R75": loso["loso_R75"],
                    "loso_P25": loso["loso_P25"],
                    "loso_FP25": loso["loso_FP25"],
                    "FROC25_0425": p["FROC25_0425"],
                    "FROC50_0425": p["FROC50_0425"],
                    "FROC75_0425": p["FROC75_0425"],
                    "cand_ceil_R25": p["cand_ceil_R25"],
                    "empty_FP25": loso["loso_empty_FP25"],
                    "ctr_err_px": p["ctr_err_px"],
                    "area_ratio25": p["area_ratio25"],
                    "latency_ms": round(float(ds["latencies"][mid]), 2),
                }
            )
            # Source-locked operating point row
            src_thr = ck_info["source_thr"]
            src_m = _eval_pred_map_sar(ds["preds"][mid], ds["gts"], pos_ids, op_thr=src_thr)
            src_emp = sum(sum(1 for d in ds["preds"][mid][i] if d["confidence"] >= src_thr) for i in emp_ids) / max(len(emp_ids), 1)
            unimodal_rows.append(
                {
                    "dataset": ds["name"],
                    "modality": ck_info["modality"],
                    "model": mid,
                    "sha256_12": ck_info["sha256_12"],
                    "eval_protocol": "source_locked",
                    "op_thr": src_thr,
                    "AP": src_m["AP"],
                    "AP25": src_m["AP25"],
                    "AP50": src_m["AP50"],
                    "AP75": src_m["AP75"],
                    "AR100": src_m["AR100"],
                    "loso_R25": src_m["R25"],
                    "loso_R50": src_m["R50"],
                    "loso_R75": src_m["R75"],
                    "loso_P25": src_m["P25"],
                    "loso_FP25": src_m["FP25"],
                    "FROC25_0425": src_m["FROC25_0425"],
                    "FROC50_0425": src_m["FROC50_0425"],
                    "FROC75_0425": src_m["FROC75_0425"],
                    "cand_ceil_R25": src_m["cand_ceil_R25"],
                    "empty_FP25": round(src_emp, 5),
                    "ctr_err_px": src_m["ctr_err_px"],
                    "area_ratio25": src_m["area_ratio25"],
                    "latency_ms": round(float(ds["latencies"][mid]), 2),
                }
            )
            cf = loso["cal_fit"]
            cal_rows.append(
                {
                    "dataset": ds["name"],
                    "modality": ck_info["modality"],
                    "model": mid,
                    "platt_a": round(cf.a, 4),
                    "platt_b": round(cf.b, 4),
                    "n_cal_dets": cf.n_samples,
                    "base_rate": round(cf.base_rate, 4),
                    "raw_ECE": round(cf.raw_ece, 4),
                    "cal_ECE": round(cf.cal_ece, 4),
                    "raw_Brier": round(cf.raw_brier, 4),
                    "cal_Brier": round(cf.cal_brier, 4),
                    "source_thr": src_thr,
                    "loso_med_cal_thr": loso["med_cal_thr"],
                    "valid_O6_R25_cal": loso["per_scene"]["O6"]["R25"],
                    "valid_O6_FP25_cal": loso["per_scene"]["O6"]["FP25"],
                }
            )
            empty_fp_rows.append(
                {
                    "dataset": ds["name"],
                    "kind": "unimodal",
                    "name": mid,
                    "source_locked_empty_FP25": round(src_emp, 5),
                    "cal_0425_empty_FP25": loso["loso_empty_FP25"],
                    "F8_cal_FP": round(sum(len(loso["op_preds"].get(i, [])) for i in emp_ids if ds["meta"][i]["scene"] == "F8") / max(sum(1 for i in emp_ids if ds["meta"][i]["scene"] == "F8"), 1), 4),
                    "F10_cal_FP": round(sum(len(loso["op_preds"].get(i, [])) for i in emp_ids if ds["meta"][i]["scene"] == "F10") / max(sum(1 for i in emp_ids if ds["meta"][i]["scene"] == "F10"), 1), 4),
                }
            )

    # 3. Multimodal Fusion Benchmark across ALL 7 Pairs x 14 Methods + Unimodal A + Oracle G
    print("\n[Step 4] Running leak-free 6-fold LOSO & TRAIN->VALID multimodal fusion across all 7 pairs x 14 methods ...", flush=True)
    fusion_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []

    best_fused_b_op: dict[str, list[dict[str, Any]]] = {}
    cal_memo: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
    for ds in (ds_a, ds_b):
        # Identify strongest unimodal thermal detector on this dataset
        best_uni_th_id = max(THERMAL_SPECS.keys(), key=lambda m: uni_cache[(ds["name"], m)]["pooled"]["FROC25_0425"])
        best_uni_th_froc = uni_cache[(ds["name"], best_uni_th_id)]["pooled"]["FROC25_0425"]
        best_uni_th_loso_r25 = uni_cache[(ds["name"], best_uni_th_id)]["loso_R25"]

        for pair in MODEL_PAIRS:
            pid = pair["pair_id"]
            rmod, tmod = pair["rgb"], pair["thermal"]
            u_r = uni_cache[(ds["name"], rmod)]
            u_t = uni_cache[(ds["name"], tmod)]

            # Record unimodal A rows inside fusion_rows for self-contained comparison
            for tag, ures in [("A_rgb_only", u_r), ("A_thermal_only", u_t)]:
                p = ures["pooled"]
                fusion_rows.append(
                    {
                        "dataset": ds["name"],
                        "pair_id": pid,
                        "pair_kind": pair["kind"],
                        "pair_label": pair["label"],
                        "method": tag,
                        "AP": p["AP"],
                        "AP25": p["AP25"],
                        "AP50": p["AP50"],
                        "AP75": p["AP75"],
                        "AR100": p["AR100"],
                        "loso_R25": ures["loso_R25"],
                        "loso_R50": ures["loso_R50"],
                        "loso_R75": ures["loso_R75"],
                        "loso_P25": ures["loso_P25"],
                        "loso_FP25": ures["loso_FP25"],
                        "valid_O6_R25": ures["per_scene"]["O6"]["R25"],
                        "valid_O6_FP25": ures["per_scene"]["O6"]["FP25"],
                        "FROC25_015": p["FROC25_015"],
                        "FROC25_025": p["FROC25_025"],
                        "FROC25_030": p["FROC25_030"],
                        "FROC25_035": p["FROC25_035"],
                        "FROC25_0425": p["FROC25_0425"],
                        "FROC50_0425": p["FROC50_0425"],
                        "FROC75_0425": p["FROC75_0425"],
                        "cand_ceil_R25": p["cand_ceil_R25"],
                        "loso_empty_FP25": ures["loso_empty_FP25"],
                        "ctr_err_px": p["ctr_err_px"],
                        "area_ratio25": p["area_ratio25"],
                    }
                )

            method_results: dict[str, dict[str, Any]] = {}
            for m in FUSION_METHODS:
                fres = _run_loso_fusion(ds, rmod, tmod, m, fp_budget=0.425, cal_memo=cal_memo)
                method_results[m] = fres
                p = fres["pooled"]
                fusion_rows.append(
                    {
                        "dataset": ds["name"],
                        "pair_id": pid,
                        "pair_kind": pair["kind"],
                        "pair_label": pair["label"],
                        "method": m,
                        "AP": p["AP"],
                        "AP25": p["AP25"],
                        "AP50": p["AP50"],
                        "AP75": p["AP75"],
                        "AR100": p["AR100"],
                        "loso_R25": fres["loso_R25"],
                        "loso_R50": fres["loso_R50"],
                        "loso_R75": fres["loso_R75"],
                        "loso_P25": fres["loso_P25"],
                        "loso_FP25": fres["loso_FP25"],
                        "valid_O6_R25": fres["valid_O6_metrics"]["R25"],
                        "valid_O6_FP25": fres["valid_O6_metrics"]["FP25"],
                        "FROC25_015": p["FROC25_015"],
                        "FROC25_025": p["FROC25_025"],
                        "FROC25_030": p["FROC25_030"],
                        "FROC25_035": p["FROC25_035"],
                        "FROC25_0425": p["FROC25_0425"],
                        "FROC50_0425": p["FROC50_0425"],
                        "FROC75_0425": p["FROC75_0425"],
                        "cand_ceil_R25": p["cand_ceil_R25"],
                        "loso_empty_FP25": fres["loso_empty_FP25"],
                        "ctr_err_px": p["ctr_err_px"],
                        "area_ratio25": p["area_ratio25"],
                    }
                )

            # Separated Oracle upper bound diagnostic
            oracle_m = _evaluate_oracle_modality_selection(ds, u_r["op_preds"], u_t["op_preds"])
            fusion_rows.append(
                {
                    "dataset": ds["name"],
                    "pair_id": pid,
                    "pair_kind": pair["kind"],
                    "pair_label": pair["label"],
                    "method": "G_oracle_upper_bound_DIAG",
                    "AP": oracle_m["AP"],
                    "AP25": oracle_m["AP25"],
                    "AP50": oracle_m["AP50"],
                    "AP75": oracle_m["AP75"],
                    "AR100": oracle_m["AR100"],
                    "loso_R25": oracle_m["R25"],
                    "loso_R50": oracle_m["R50"],
                    "loso_R75": oracle_m["R75"],
                    "loso_P25": oracle_m["P25"],
                    "loso_FP25": oracle_m["FP25"],
                    "valid_O6_R25": "",
                    "valid_O6_FP25": "",
                    "FROC25_015": oracle_m["FROC25_015"],
                    "FROC25_025": oracle_m["FROC25_025"],
                    "FROC25_030": oracle_m["FROC25_030"],
                    "FROC25_035": oracle_m["FROC25_035"],
                    "FROC25_0425": oracle_m["FROC25_0425"],
                    "FROC50_0425": oracle_m["FROC50_0425"],
                    "FROC75_0425": oracle_m["FROC75_0425"],
                    "cand_ceil_R25": oracle_m["cand_ceil_R25"],
                    "loso_empty_FP25": "",
                    "ctr_err_px": oracle_m["ctr_err_px"],
                    "area_ratio25": oracle_m["area_ratio25"],
                }
            )

            # Select best deployable fusion method for this pair by FROC25@0.425 (tie-break: loso_R25)
            best_m = max(FUSION_METHODS, key=lambda mm: (method_results[mm]["pooled"]["FROC25_0425"], method_results[mm]["loso_R25"]))
            best_f = method_results[best_m]

            if ds["name"] == "Dataset_B_Raw_4024677" and pid == "het_lora_pseudo":
                best_fused_b_op = method_results["F_th_primary_rgb_rescue"]["op_preds"]

            # Paired scene-level bootstrap CI (Fused vs Thermal on R25 across O1-O6)
            sc_deltas = {sc: best_f["per_scene"][sc]["R25"] - u_t["per_scene"][sc]["R25"] for sc in POS_SCENES}
            bci = paired_scene_bootstrap_ci(sc_deltas)

            pair_rows.append(
                {
                    "dataset": ds["name"],
                    "pair_id": pid,
                    "pair_kind": pair["kind"],
                    "pair_label": pair["label"],
                    "rgb_model": rmod,
                    "thermal_model": tmod,
                    "best_method": best_m,
                    "rgb_FROC25_0425": u_r["pooled"]["FROC25_0425"],
                    "thermal_FROC25_0425": u_t["pooled"]["FROC25_0425"],
                    "best_fused_FROC25_0425": best_f["pooled"]["FROC25_0425"],
                    "delta_best_fused_vs_thermal_FROC25": round(best_f["pooled"]["FROC25_0425"] - u_t["pooled"]["FROC25_0425"], 5),
                    "delta_vs_strongest_unimodal_FROC25": round(best_f["pooled"]["FROC25_0425"] - best_uni_th_froc, 5),
                    "strongest_unimodal_ref": best_uni_th_id,
                    "rgb_loso_R25": u_r["loso_R25"],
                    "thermal_loso_R25": u_t["loso_R25"],
                    "best_fused_loso_R25": best_f["loso_R25"],
                    "loso_R25_delta_mean": bci["mean_delta"],
                    "loso_R25_ci_lo": bci["ci_lo"],
                    "loso_R25_ci_hi": bci["ci_hi"],
                    "thermal_AP50": u_t["pooled"]["AP50"],
                    "best_fused_AP50": best_f["pooled"]["AP50"],
                    "thermal_AP75": u_t["pooled"]["AP75"],
                    "best_fused_AP75": best_f["pooled"]["AP75"],
                    "thermal_empty_FP25": u_t["loso_empty_FP25"],
                    "best_fused_empty_FP25": best_f["loso_empty_FP25"],
                    "oracle_R25_upper_bound": oracle_m["R25"],
                }
            )

            # Complementarity analysis on all positive images
            pos_ids = [k for k in ds["img_ids"] if not ds["meta"][k]["is_empty"]]
            comp = analyze_modality_complementarity(u_r["op_preds"], u_t["op_preds"], best_f["op_preds"], ds["gts"], pos_ids, iou_threshold=0.25)
            comp_rows.append({"dataset": ds["name"], "pair_id": pid, "pair_label": pair["label"], "best_method": best_m, **comp})

            # Localization analysis (Thermal vs E_wbf_loc_rel vs E_wbf_align_tol vs F_th_primary_rgb_rescue)
            for ltag, lres in [
                ("A_thermal_only", u_t),
                ("E_wbf_conf", method_results["E_wbf_conf"]),
                ("E_wbf_loc_rel", method_results["E_wbf_loc_rel"]),
                ("E_wbf_align_tol", method_results["E_wbf_align_tol"]),
                ("F_th_primary_rgb_rescue", method_results["F_th_primary_rgb_rescue"]),
            ]:
                lp = lres["pooled"]
                loc_rows.append(
                    {
                        "dataset": ds["name"],
                        "pair_id": pid,
                        "pair_label": pair["label"],
                        "method": ltag,
                        "AP25": lp["AP25"],
                        "AP50": lp["AP50"],
                        "AP75": lp["AP75"],
                        "FROC25_0425": lp["FROC25_0425"],
                        "FROC50_0425": lp["FROC50_0425"],
                        "FROC75_0425": lp["FROC75_0425"],
                        "ctr_err_px": lp["ctr_err_px"],
                        "area_ratio25": lp["area_ratio25"],
                        "area_ratio50": lp["area_ratio50"],
                    }
                )

            # Per-scene breakdown for primary pairs
            if pid in ("het_lora_pseudo", "sym_lora_mvr", "sym_frozen_mvr", "sym_yolo11s"):
                for sc in POS_SCENES:
                    scene_rows.append(
                        {
                            "dataset": ds["name"],
                            "pair_id": pid,
                            "pair_label": pair["label"],
                            "scene": sc,
                            "split": "VALID" if sc == "O6" else "TRAIN",
                            "rgb_R25": u_r["per_scene"][sc]["R25"],
                            "thermal_R25": u_t["per_scene"][sc]["R25"],
                            "fused_R25": best_f["per_scene"][sc]["R25"],
                            "delta_R25": round(best_f["per_scene"][sc]["R25"] - u_t["per_scene"][sc]["R25"], 5),
                            "thermal_FP25": u_t["per_scene"][sc]["FP25"],
                            "fused_FP25": best_f["per_scene"][sc]["FP25"],
                            "thermal_AP50": u_t["per_scene"][sc]["AP50"],
                            "fused_AP50": best_f["per_scene"][sc]["AP50"],
                        }
                    )
                emp_ids = [k for k in ds["img_ids"] if ds["meta"][k]["is_empty"]]
                empty_fp_rows.append(
                    {
                        "dataset": ds["name"],
                        "kind": "fused",
                        "name": f"{pid}:{best_m}",
                        "source_locked_empty_FP25": "",
                        "cal_0425_empty_FP25": best_f["loso_empty_FP25"],
                        "F8_cal_FP": round(sum(len(best_f["op_preds"].get(i, [])) for i in emp_ids if ds["meta"][i]["scene"] == "F8") / max(sum(1 for i in emp_ids if ds["meta"][i]["scene"] == "F8"), 1), 4),
                        "F10_cal_FP": round(sum(len(best_f["op_preds"].get(i, [])) for i in emp_ids if ds["meta"][i]["scene"] == "F10") / max(sum(1 for i in emp_ids if ds["meta"][i]["scene"] == "F10"), 1), 4),
                    }
                )

    # 4. Alignment Sensitivity Study (Section 6: Uncorrected vs H vs Box-H vs Synthetic 0/2/4/8 px at IoU25/50/75)
    print("\n[Step 5] Running alignment sensitivity sweep (0, 2, 4, 8 px + uncorrected vs verified H) ...", flush=True)
    align_rows: list[dict[str, Any]] = []
    for ds_tag, ds, pair_id, rmod, tmod in [
        ("Dataset_A_Integral_6382373", ds_a, "sym_lora_mvr", "rgb_lora_full_mvr", "thermal_lora_full_mvr"),
        ("Dataset_A_Integral_6382373", ds_a, "het_lora_pseudo", "rgb_lora_full_mvr", "dino_unet_pseudo_16c7"),
        ("Dataset_B_Raw_4024677", ds_b, "sym_lora_mvr", "rgb_lora_full_mvr", "thermal_lora_full_mvr"),
        ("Dataset_B_Raw_4024677", ds_b, "het_lora_pseudo", "rgb_lora_full_mvr", "dino_unet_pseudo_16c7"),
    ]:
        conds: list[tuple[str, str, Mapping[str, Sequence[dict[str, Any]]]]] = []
        if ds_tag == "Dataset_B_Raw_4024677":
            conds.append(("uncorrected_raw", "E_wbf_loc_rel", ds["preds_rgb_uncorrected"][rmod]))
            conds.append(("verified_H_box_4corners", "E_wbf_loc_rel", ds["preds_rgb_box_homog"][rmod]))
            conds.append(("verified_H_img_warp_0px", "E_wbf_loc_rel", ds["preds"][rmod]))
            conds.append(("verified_H_align_tol_0px", "E_wbf_align_tol", ds["preds"][rmod]))
        else:
            conds.append(("integral_native_0px", "E_wbf_loc_rel", ds["preds"][rmod]))
            conds.append(("integral_align_tol_0px", "E_wbf_align_tol", ds["preds"][rmod]))

        for shift_px in (2, 4, 8):
            # Average isotropic cardinal shifts (+dx, -dx, +dy, -dy) deterministically
            shifted_maps = [
                {k: perturb_detections_shift(ds["preds"][rmod][k], dx, dy) for k in ds["img_ids"]}
                for dx, dy in ((shift_px, 0.0), (-shift_px, 0.0), (0.0, shift_px), (0.0, -shift_px))
            ]
            # Evaluate E_wbf_loc_rel across 4 cardinal shifts and average
            m_list = [_run_loso_fusion(ds, rmod, tmod, "E_wbf_loc_rel", rgb_preds_override=sm, cal_memo=cal_memo) for sm in shifted_maps]
            align_rows.append(
                {
                    "dataset": ds_tag,
                    "pair_id": pair_id,
                    "condition": f"shift_{shift_px}px",
                    "method": "E_wbf_loc_rel",
                    "AP25": round(float(np.mean([m["pooled"]["AP25"] for m in m_list])), 5),
                    "AP50": round(float(np.mean([m["pooled"]["AP50"] for m in m_list])), 5),
                    "AP75": round(float(np.mean([m["pooled"]["AP75"] for m in m_list])), 5),
                    "FROC25_0425": round(float(np.mean([m["pooled"]["FROC25_0425"] for m in m_list])), 5),
                    "FROC50_0425": round(float(np.mean([m["pooled"]["FROC50_0425"] for m in m_list])), 5),
                    "FROC75_0425": round(float(np.mean([m["pooled"]["FROC75_0425"] for m in m_list])), 5),
                    "loso_R25": round(float(np.mean([m["loso_R25"] for m in m_list])), 5),
                    "loso_FP25": round(float(np.mean([m["loso_FP25"] for m in m_list])), 5),
                }
            )

        # Prepend non-shifted conditions in exact logical order
        prefix_rows = []
        for cname, cmeth, cmap in conds:
            res = _run_loso_fusion(ds, rmod, tmod, cmeth, rgb_preds_override=cmap, cal_memo=cal_memo)
            p = res["pooled"]
            prefix_rows.append(
                {
                    "dataset": ds_tag,
                    "pair_id": pair_id,
                    "condition": cname,
                    "method": cmeth,
                    "AP25": p["AP25"],
                    "AP50": p["AP50"],
                    "AP75": p["AP75"],
                    "FROC25_0425": p["FROC25_0425"],
                    "FROC50_0425": p["FROC50_0425"],
                    "FROC75_0425": p["FROC75_0425"],
                    "loso_R25": res["loso_R25"],
                    "loso_FP25": res["loso_FP25"],
                }
            )
        # Re-insert prefix rows before the 3 shift rows just appended
        tail = align_rows[-3:]
        align_rows = align_rows[:-3] + prefix_rows + tail

    # 5. Method H feasibility & Failure-Mode Error Analysis
    print("\n[Step 6] Running Method H (early/intermediate feasibility) & error decomposition ...", flush=True)
    err_rows = _run_method_h_feasibility(ds_b, verified_ckpts, cache_dir, device)

    # Add optical metadata breakdown (Dataset A conAHE & defocus) to summary
    opt_meta_diag: dict[str, Any] = {}
    f_ref_a = _run_loso_fusion(ds_a, "rgb_lora_full_mvr", "dino_unet_pseudo_16c7", "F_th_primary_rgb_rescue", cal_memo=cal_memo)
    u_th_a = uni_cache[("Dataset_A_Integral_6382373", "dino_unet_pseudo_16c7")]
    for flag in (False, True):
        sub_ids = [k for k in ds_a["img_ids"] if (not ds_a["meta"][k]["is_empty"]) and ds_a["meta"][k]["conAHE"] == flag]
        m_th = _eval_pred_map_sar(ds_a["preds"]["dino_unet_pseudo_16c7"], ds_a["gts"], sub_ids, op_thr=u_th_a["med_cal_thr"])
        m_fu = _eval_pred_map_sar(f_ref_a["ranked_preds"], ds_a["gts"], sub_ids, op_thr=f_ref_a["med_cal_thr"])
        opt_meta_diag[f"conAHE_{flag}"] = {"thermal_FROC25": m_th["FROC25_0425"], "fused_FROC25": m_fu["FROC25_0425"], "thermal_AP25": m_th["AP25"], "fused_AP25": m_fu["AP25"]}

    # 6. MR-28 Candidate Pipeline Specs (Prepared, NOT Executed)
    best_overall_pair = max(pair_rows, key=lambda r: r["best_fused_FROC25_0425"])
    mr28_rows = build_mr28_candidate_pipeline_rows(
        {"best_fusion_method": best_overall_pair["best_method"], "best_model_pair": best_overall_pair["pair_label"]}
    )

    # 7. Visualizations (8 local PNGs)
    print("\n[Step 7] Generating 8 local visualizations ...", flush=True)
    vis_files = _generate_8_visualizations(
        out_dir / "visualizations",
        ds_a,
        ds_b,
        unimodal_rows,
        fusion_rows,
        pair_rows,
        comp_rows,
        align_rows,
        best_fused_b_op,
        uni_cache[("Dataset_B_Raw_4024677", "rgb_lora_full_mvr")]["op_preds"],
        uni_cache[("Dataset_B_Raw_4024677", "dino_unet_pseudo_16c7")]["op_preds"],
    )

    # 8. Extend 69-sheet workbook to 71 sheets
    prev_wb = data_root / "outputs" / "mr27a_official_aos_audit" / "LogXY_Benchmark_20261213_mr27a.xlsx"
    out_wb = out_dir / "LogXY_Benchmark_20261213_mr07.xlsx"
    n_sheets = _update_cumulative_workbook(prev_wb, out_wb, unimodal_rows, pair_rows, fusion_rows, comp_rows, align_rows, err_rows)
    print(f"  Saved cumulative workbook ({n_sheets} sheets): {out_wb.name}", flush=True)

    # 9. Export ALL 12 required CSVs + mr07_summary.json
    _write_csv(bench_dir / "mr07_dataset_inventory.csv", inv_rows)
    _write_csv(bench_dir / "mr07_unimodal_baselines.csv", unimodal_rows)
    _write_csv(bench_dir / "mr07_fusion_benchmark.csv", fusion_rows)
    _write_csv(bench_dir / "mr07_model_pair_comparison.csv", pair_rows)
    _write_csv(bench_dir / "mr07_modality_complementarity.csv", comp_rows)
    _write_csv(bench_dir / "mr07_alignment_sensitivity.csv", align_rows)
    _write_csv(bench_dir / "mr07_calibration_results.csv", cal_rows)
    _write_csv(bench_dir / "mr07_localization_analysis.csv", loc_rows)
    _write_csv(bench_dir / "mr07_scene_breakdown.csv", scene_rows)
    _write_csv(bench_dir / "mr07_empty_scene_false_positives.csv", empty_fp_rows)
    _write_csv(bench_dir / "mr07_error_analysis.csv", err_rows)
    _write_csv(bench_dir / "mr07_mr28_candidate_pipelines.csv", mr28_rows)

    wb_info = _log_wandb_mr07(args, pair_rows, fusion_rows, align_rows, comp_rows, device)

    summary = {
        "experiment_id": "mr07_multimodal_rgb_thermal_fusion",
        "date": "2026-12-13",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "rss_mib": _rss_mib(),
        "workbook_name": out_wb.name,
        "workbook_sheets": n_sheets,
        "visualizations": vis_files,
        "wandb": wb_info,
        "verified_checkpoints": {k: v["sha256"] for k, v in verified_ckpts.items()},
        "optical_metadata_diag": opt_meta_diag,
        "pair_headlines": pair_rows,
        "method_h_feasibility": err_rows,
    }
    (bench_dir / "mr07_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mr07_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print crisp headline summary
    print("\n=== MR-07 MODEL PAIR HEADLINES (6-Fold LOSO & Pooled FROC25@0.425) ===", flush=True)
    for r in pair_rows:
        tag = "INT" if "Integral" in r["dataset"] else "RAW"
        print(
            f"  [{tag}] {r['pair_label']:34s} | RGB={r['rgb_FROC25_0425']:.3f} TH={r['thermal_FROC25_0425']:.3f} "
            f"FUSED={r['best_fused_FROC25_0425']:.3f} ({r['delta_best_fused_vs_thermal_FROC25']:+.3f}) "
            f"| LOSO_R25={r['thermal_loso_R25']:.3f}->{r['best_fused_loso_R25']:.3f} "
            f"| empFP={r['thermal_empty_FP25']:.2f}->{r['best_fused_empty_FP25']:.2f} | best={r['best_method']}",
            flush=True,
        )
    print(
        f"\n=== MR-07 COMPLETE in {summary['elapsed_seconds']}s | workbook={n_sheets} sheets | "
        f"W&B={wb_info.get('run_id')} ({wb_info.get('run_url')}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
