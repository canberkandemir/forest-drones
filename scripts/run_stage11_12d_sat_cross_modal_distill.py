#!/usr/bin/env python3
"""Stage 11.12D: Satellite-Pretrained Cross-Modal Teacher-Student Distillation for AOS.

Controlled zero-leakage 6-fold scene-disjoint LOSO distillation study:
  - Arm 0 (reused 11.6): Non-distilled ViT-S Web student baseline.
  - Arm 1 (reused 11.6): ViT-S Web teacher -> ViT-S student (feature KD).
  - Arm 2 (reused 11.7): ViT-S Web teacher -> ViT-S student (contrastive KD).
  - Arm 3 (new, 6 folds): Frozen ViT-L SAT-493M teacher -> ViT-S student (FG-aware feat+sem KD).
  - Arm 3u (new, O6):    Uniform-weight ablation (alpha_fg=0.0) isolating anti-fragmentation.
  - Arm 4 (new, 6 folds): Frozen ViT-L SAT-493M teacher -> ViT-S student (collision-guarded ctr KD).
  - Arm 5 (new, 6 folds): Frozen ViT-L SAT-493M teacher -> ViT-S student (combined feat+sem+ctr KD).
  - Arm 6 (new, 6 folds): Matched ViT-L Web teacher -> ViT-S student control (FG-aware feat+sem KD).
  - Arm 7 (new, O6 opt.): Frozen ViT-L SAT-493M teacher -> ViT-L SAT-493M student pilot.
  - 3-seed stability repeat (20261210/11/12) on fold O6 for best SAT arm & Arm 6 control.

Inference DinoUNetInspired architecture is NEVER modified (CrossDimDistillationBridge is
training-only: 620,000 bridge params, 0 inference overhead).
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

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr28_multiview_multimodal_fusion import run_canonical_mr25_exact
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation.boundary_occlusion import (
    compute_boundary_f1_and_hd95,
    compute_boundary_iou,
    compute_component_compactness_and_fill,
    compute_mask_iou_and_dice,
    decompose_empty_forest_clutter,
    decompose_ir_detection_errors,
)
from forestpersons.segmentation.sat_cross_modal_distillation import (
    CANONICAL_AOS_DISTILL_MODES,
    POSITIVE_AOS_SCENES,
    CrossDimDistillationBridge,
    ForegroundAwareCrossDimDistillationLoss,
    compute_feature_alignment_metrics,
    encode_with_adapter_features_from_semantic_grids,
    verify_fold_disjointness,
)
from forestpersons.segmentation.statistical_ablation import (
    apply_family_holm_correction,
    paired_bootstrap_with_effect_size,
    summarize_multiseed_runs,
)
from forestpersons.stage11_12a_dinovtree_fusion import (
    POS_SCENES,
    compute_stage11_12a_holm_contrasts,
    evaluate_40vp_dual_loso,
)
from forestpersons.stage11_12b_convnext_vits_fusion import (
    assert_stage11_12b_split_allowed,
    compute_image_level_holm_contrasts,
    evaluate_single_frame_suite,
    extract_dets_from_prob_dict,
    select_atomic_threshold_at_iou,
    sha256_file,
)


def _rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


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


def _load_gray_rgb_320(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return np.stack([g, g, g], axis=0)


def _decode_from_fapm(model: Any, fapm_feats: Sequence[torch.Tensor], out_hw: tuple[int, int]) -> torch.Tensor:
    f4, f8, f16, f32 = fapm_feats
    dec = model.decode16(f32, f16)
    dec = model.decode8(dec, f8)
    dec = model.decode4(dec, f4)
    dec = torch.nn.functional.interpolate(dec, size=out_hw, mode="bilinear", align_corners=False)
    return model.full_resolution(dec)


def _extract_grids_cached(
    model: Any,
    imgs_np: np.ndarray,
    embed_dim: int,
    npy_path: Path,
    device: torch.device,
    *,
    batch_size: int = 16,
    label: str = "",
    mmap_on_hit: bool = False,
) -> np.ndarray:
    expected_shape = (len(imgs_np), 4, embed_dim, 16, 20)
    if npy_path.is_file():
        arr = np.load(npy_path, mmap_mode="r")
        if tuple(arr.shape) == expected_shape and arr.dtype == np.float32:
            print(f"  [feat-cache hit] {label}: {npy_path.name} {arr.shape}{' (mmap)' if mmap_on_hit else ''}", flush=True)
            return arr if mmap_on_hit else np.asarray(arr)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.empty(expected_shape, dtype=np.float32)
    t0 = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            grids = model.extract_semantic_grids(xb)
            for li, g in enumerate(grids):
                out[i0 : i0 + len(xb), li] = g.cpu().numpy().astype(np.float32)
    _sync(device)
    np.save(npy_path, out)
    print(f"  [feat-cache built] {label}: {len(imgs_np)} imgs -> {npy_path.name} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if mmap_on_hit:
        del out
        return np.load(npy_path, mmap_mode="r")
    return out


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
            gb = torch.from_numpy(np.asarray(grids_np[i0 : i0 + len(xb)], dtype=np.float32)).to(device=device)
            logits = model.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
            out[i0 : i0 + len(xb)] = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
    return out


def _load_pop_split(art_root: Path, cfg_ds: Mapping[str, Any], split_name: str) -> dict[str, Any]:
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
    gt_by_id: dict[str, list[EvaluationGroundTruth]] = {}
    flight_by_id: dict[str, str] = {}
    for i, it in enumerate(recs):
        iid = int(it["image_id"])
        sk = str(iid)
        fn = str(im_by_id[iid]["file_name"])
        fl = fn.split("_")[0]
        assert_stage11_12b_split_allowed(split_name, fl)
        with Image.open(pop_val / "JPEGImages" / fn) as im:
            sw, sh = im.size
            g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        imgs[i] = np.stack([g, g, g], axis=0)
        keys.append(sk)
        sizes.append((int(sw), int(sh)))
        flight_by_id[sk] = fl
        gt_by_id[sk] = [
            EvaluationGroundTruth(sk, int(a["id"]), [float(a["bbox"][0]), float(a["bbox"][1]), float(a["bbox"][0]) + float(a["bbox"][2]), float(a["bbox"][1]) + float(a["bbox"][3])])
            for a in anns_by_img.get(iid, [])
            if float(a["bbox"][2]) > 0 and float(a["bbox"][3]) > 0
        ]
    return {"imgs": imgs, "keys": keys, "sizes": sizes, "gt_by_id": gt_by_id, "flight_by_id": flight_by_id}


def _build_fresh_student(shared_backbone: Any, spec: Any) -> Any:
    from forestpersons.segmentation import DinoUNetInspired
    return DinoUNetInspired(
        shared_backbone,
        hidden_size=spec.hidden_size,
        layer_indices=spec.layer_indices,
        image_mean=spec.image_mean,
        image_std=spec.image_std,
    )


def _train_distill_fold(
    *,
    arm_id: str,
    fold_tag: str,
    seed: int,
    student_backbone: Any,
    student_spec: Any,
    teacher_embed_dim: int,
    use_semantic_bridge: bool,
    lambda_feat: float,
    lambda_sem: float,
    lambda_ctr: float,
    lambda_sem_ctr: float,
    alpha_fg: float,
    tr_imgs_o: np.ndarray,
    tr_masks_o: np.ndarray,
    tr_grids_o: np.ndarray,
    tr_imgs_f: np.ndarray,
    tr_masks_f: np.ndarray,
    tr_grids_f: np.ndarray,
    ca_imgs: np.ndarray,
    ca_masks: np.ndarray,
    ca_grids: np.ndarray,
    pair_imgs_aos: np.ndarray,
    pair_grids_aos: np.ndarray,
    t_r0_fapm: Sequence[np.ndarray],
    t_r0_sem: Sequence[np.ndarray],
    t_r0_probs: np.ndarray,
    pair_r0_map: np.ndarray,
    pair_indices: Sequence[int],
    ckpt_path: Path,
    hist_path: Path,
    cfg_tr: Mapping[str, Any],
    device: torch.device,
    skip_cached: bool,
    tracker: ExperimentTracker | None,
    wandb_step: list[int],
    log_to_wandb: bool,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], float, dict[str, int]]:
    from forestpersons.segmentation import BinarySegmentationLoss

    bridge_info = CrossDimDistillationBridge(
        pyramid_channels=(32, 64, 128, 256),
        adapter_dim=128,
        teacher_embed_dim=teacher_embed_dim,
        use_semantic_bridge=use_semantic_bridge,
    ).param_breakdown()

    if skip_cached and ckpt_path.is_file() and hist_path.is_file():
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        tot_s = float(sum(float(r.get("epoch_seconds", 0.0)) for r in hist))
        print(f"    [ckpt hit] {arm_id:24s} fold={fold_tag:3s} seed={seed}", flush=True)
        return (pl["trainable_state"] if isinstance(pl, dict) and "trainable_state" in pl else pl), hist, tot_s, bridge_info

    torch.manual_seed(seed)
    np.random.seed(seed)
    student = _build_fresh_student(student_backbone, student_spec).to(device)
    bridge = CrossDimDistillationBridge(
        pyramid_channels=(32, 64, 128, 256),
        adapter_dim=128,
        teacher_embed_dim=teacher_embed_dim,
        use_semantic_bridge=use_semantic_bridge,
    ).to(device)

    seg_crit = BinarySegmentationLoss()
    kd_crit = ForegroundAwareCrossDimDistillationLoss(
        lambda_feat=lambda_feat,
        lambda_sem=lambda_sem,
        lambda_ctr=lambda_ctr,
        lambda_sem_ctr=lambda_sem_ctr,
        alpha_fg=alpha_fg,
        temperature=float(cfg_tr["temperature"]),
        fn_cos_threshold=float(cfg_tr["fn_cos_threshold"]),
        neighbor_radius=int(cfg_tr["neighbor_radius"]),
        anchors_per_scale=tuple(int(x) for x in cfg_tr["anchors_per_scale"]),
        sem_anchors_per_scale=tuple(int(x) for x in cfg_tr["sem_anchors_per_scale"]),
        salience_thr=float(cfg_tr["salience_thr"]),
    )

    params_s = [p for p in student.parameters() if p.requires_grad]
    params_b = [p for p in bridge.parameters() if p.requires_grad]
    all_params = params_s + params_b
    opt = torch.optim.AdamW(all_params, lr=float(cfg_tr["lr"]), weight_decay=float(cfg_tr["weight_decay"]))

    epochs = int(cfg_tr["epochs"])
    batch_size = int(cfg_tr["batch_size"])
    distill_bs = int(cfg_tr["distill_bs"])
    grad_clip = float(cfg_tr["grad_clip"])
    rng = np.random.default_rng(seed)
    n_tr = len(tr_imgs_o)
    n_pairs = len(pair_indices)
    hist: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Preload 30 unique teacher R0 views once onto device (~207 MB total) to eliminate
    # per-step CPU->MPS transfers (~21 GB/fold) without altering any math or RNG order.
    t_r0_fapm_dev = [torch.from_numpy(np.ascontiguousarray(tf)).to(device=device, dtype=torch.float32) for tf in t_r0_fapm]
    t_r0_probs_dev = torch.from_numpy(np.ascontiguousarray(t_r0_probs)).to(device=device, dtype=torch.float32)
    t_r0_sem_dev = (
        [torch.from_numpy(np.ascontiguousarray(ts)).to(device=device, dtype=torch.float32) for ts in t_r0_sem]
        if use_semantic_bridge
        else None
    )
    pair_r0_map_arr = np.asarray(pair_r0_map, dtype=np.int64)
    pair_indices_arr = np.asarray(pair_indices, dtype=np.int64)

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        student.train()
        bridge.train()
        order = rng.permutation(n_tr)
        flips = rng.random(n_tr) < 0.5
        s_seg_t = torch.zeros((), device=device, dtype=torch.float32)
        s_feat_t = torch.zeros((), device=device, dtype=torch.float32)
        s_sem_t = torch.zeros((), device=device, dtype=torch.float32)
        s_ctr_t = torch.zeros((), device=device, dtype=torch.float32)
        s_scos_t = torch.zeros((), device=device, dtype=torch.float32)
        s_tot_t = torch.zeros((), device=device, dtype=torch.float32)
        s_psim = s_nsim = s_vneg = 0.0
        steps = 0

        for i0 in range(0, n_tr, batch_size):
            idxs = order[i0 : i0 + batch_size]
            fl = flips[i0 : i0 + batch_size]
            xb_np = np.stack([tr_imgs_f[idx] if is_f else tr_imgs_o[idx] for idx, is_f in zip(idxs, fl)], axis=0)
            yb_np = np.stack([tr_masks_f[idx] if is_f else tr_masks_o[idx] for idx, is_f in zip(idxs, fl)], axis=0)
            gb_np = np.stack([tr_grids_f[idx] if is_f else tr_grids_o[idx] for idx, is_f in zip(idxs, fl)], axis=0)

            xb = torch.from_numpy(xb_np).to(device=device, dtype=torch.float32)
            yb = torch.from_numpy(yb_np).to(device=device, dtype=torch.float32)
            gb = torch.from_numpy(gb_np).to(device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            ir_logits = student.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
            sd = seg_crit(ir_logits, yb)
            seg_loss = sd["loss"] if isinstance(sd, dict) else sd

            p_sel = pair_indices_arr[rng.integers(0, n_pairs, size=distill_bs)]
            r0_sel = torch.as_tensor(pair_r0_map_arr[p_sel], device=device, dtype=torch.long)
            xa = torch.from_numpy(pair_imgs_aos[p_sel]).to(device=device, dtype=torch.float32)
            ga = torch.from_numpy(np.asarray(pair_grids_aos[p_sel], dtype=np.float32)).to(device=device, dtype=torch.float32)
            tf_fapm = [tf.index_select(0, r0_sel) for tf in t_r0_fapm_dev]
            tp_b = t_r0_probs_dev.index_select(0, r0_sel)

            sf_fused, sf_fapm = encode_with_adapter_features_from_semantic_grids(student, xa, [ga[:, li] for li in range(4)])
            sf_fapm_proj = bridge.project_pyramid(sf_fapm)
            if use_semantic_bridge and t_r0_sem_dev is not None:
                sf_sem_proj = bridge.project_semantic(sf_fused, (16, 20))
                tf_sem = [ts.index_select(0, r0_sel) for ts in t_r0_sem_dev]
            else:
                sf_sem_proj = None
                tf_sem = None

            kd = kd_crit(
                sf_fapm_proj, tf_fapm,
                student_sem_proj=sf_sem_proj, teacher_sem=tf_sem,
                teacher_probs=tp_b, rng=rng,
                collect_scalars=False,
            )
            tot_loss = seg_loss + kd["loss"]
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
            opt.step()

            s_tot_t = s_tot_t + tot_loss.detach()
            s_seg_t = s_seg_t + seg_loss.detach()
            s_feat_t = s_feat_t + kd["feat_loss"].detach()
            s_sem_t = s_sem_t + kd["sem_loss"].detach()
            s_ctr_t = s_ctr_t + kd["ctr_loss"].detach()
            s_scos_t = s_scos_t + kd["sem_cos_mean_t"].detach()
            s_psim += float(kd["pos_sim_mean"])
            s_nsim += float(kd["neg_sim_mean"])
            s_vneg += float(kd["valid_neg_frac"])
            steps += 1

        if not bool(torch.isfinite(s_tot_t).cpu().item()):
            raise RuntimeError(f"Non-finite loss in {arm_id} fold={fold_tag} ep={ep}: {s_tot_t}")
        s_seg = float(s_seg_t.cpu().item())
        s_feat = float(s_feat_t.cpu().item())
        s_sem = float(s_sem_t.cpu().item())
        s_ctr = float(s_ctr_t.cpu().item())
        s_scos = float(s_scos_t.cpu().item())

        # Monitor IR cal100 pseudo-mask Dice (no labels leak into training)
        student.eval()
        c_i = c_p = c_t = 0.0
        with torch.inference_mode():
            for i0 in range(0, len(ca_imgs), 16):
                xb = torch.from_numpy(ca_imgs[i0 : i0 + 16]).to(device=device, dtype=torch.float32)
                yb = torch.from_numpy(ca_masks[i0 : i0 + 16]).to(device=device, dtype=torch.float32)
                gb = torch.from_numpy(ca_grids[i0 : i0 + len(xb)]).to(device=device, dtype=torch.float32)
                pr = (torch.sigmoid(student.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])) >= 0.5).float()
                c_i += float((pr * yb).sum().cpu().item())
                c_p += float(pr.sum().cpu().item())
                c_t += float(yb.sum().cpu().item())
        dice = (2.0 * c_i + 1e-6) / (c_p + c_t + 1e-6)
        row = {
            "arm_id": arm_id, "fold": fold_tag, "seed": seed, "epoch": ep,
            "seg_loss": round(s_seg / max(1, steps), 5),
            "feat_loss": round(s_feat / max(1, steps), 5),
            "sem_loss": round(s_sem / max(1, steps), 5),
            "ctr_loss": round(s_ctr / max(1, steps), 5),
            "sem_cos_mean": round(s_scos / max(1, steps), 5),
            "pos_sim_mean": round(s_psim / max(1, steps), 5),
            "neg_sim_mean": round(s_nsim / max(1, steps), 5),
            "valid_neg_frac": round(s_vneg / max(1, steps), 5),
            "cal_pseudo_dice": round(dice, 5),
            "epoch_seconds": round(time.perf_counter() - t_ep, 2),
        }
        hist.append(row)
        if log_to_wandb and tracker is not None:
            wandb_step[0] += 1
            tracker.log({
                f"train/{arm_id}_{fold_tag}_s{seed}/seg_loss": row["seg_loss"],
                f"train/{arm_id}_{fold_tag}_s{seed}/feat_loss": row["feat_loss"],
                f"train/{arm_id}_{fold_tag}_s{seed}/sem_loss": row["sem_loss"],
                f"train/{arm_id}_{fold_tag}_s{seed}/ctr_loss": row["ctr_loss"],
                f"train/{arm_id}_{fold_tag}_s{seed}/cal_dice": row["cal_pseudo_dice"],
            }, step=wandb_step[0])

    dt = time.perf_counter() - t0
    state_cpu = {k: v.detach().cpu().clone() for k, v in student.trainable_state_dict().items()}
    # Atomic save: only student weights are kept for inference (bridge is training-only!)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_path.with_suffix(".pt.tmp")
    torch.save({
        "arm_id": arm_id, "fold": fold_tag, "seed": seed,
        "trainable_state": state_cpu,
        "bridge_params_discarded": bridge_info,
        "student_trainable_params": sum(v.numel() for v in state_cpu.values()),
    }, tmp_p)
    tmp_p.replace(ckpt_path)
    hist_path.write_text(json.dumps(hist, indent=2) + "\n", encoding="utf-8")

    print(
        f"    [train] {arm_id:24s} fold={fold_tag:3s} s={seed} | {epochs} ep in {dt:.1f}s "
        f"| seg={hist[-1]['seg_loss']:.4f} feat={hist[-1]['feat_loss']:.4f} sem={hist[-1]['sem_loss']:.4f} "
        f"ctr={hist[-1]['ctr_loss']:.4f} dice={hist[-1]['cal_pseudo_dice']:.4f}",
        flush=True,
    )
    del student, bridge, opt, t_r0_fapm_dev, t_r0_probs_dev, t_r0_sem_dev
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return state_cpu, hist, dt, bridge_info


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
            per_view, view_indices=vids, extrinsics_m3x4=v["orig_Ms"],
            ref_index=int(v["ref_idx"]), K=K,
            distance_d=float(v["d_opt"]), tilt_x_deg=float(v["tx_opt"]), tilt_y_deg=float(v["ty_opt"]),
            image_id=str(v["vp_id"]), source_conf_floor=conf_floor, single_view_rescue_conf=rescue_thr,
        )
        out[str(v["vp_id"])] = fused
    return out


def _eval_tier2_synthetic(
    probs_hw: np.ndarray,
    syn_scenes: Sequence[Mapping[str, Any]],
    *,
    mask_thr: float = 0.30,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    per_scene: list[dict[str, float]] = []
    for si, sc_it in enumerate(syn_scenes):
        pm = probs_hw[si]  # (256, 320)
        # Upsample binary mask to exact 512x512 synthetic silhouette resolution
        pm_t = torch.from_numpy(pm[None, None])
        pm_512 = torch.nn.functional.interpolate(pm_t, size=(512, 512), mode="bilinear", align_corners=False)[0, 0].numpy()
        pred_bin = pm_512 >= float(mask_thr)
        ren = sc_it["ren"]
        vis_union = np.zeros((512, 512), dtype=bool)
        for vm in ren["ref_visible_masks"].values():
            vis_union |= np.asarray(vm, dtype=bool)
        if not np.any(vis_union):
            continue
        biou = compute_boundary_iou(pred_bin, vis_union, width_px=2)
        miou, mdice = compute_mask_iou_and_dice(pred_bin, vis_union)
        bf1, hd95 = compute_boundary_f1_and_hd95(pred_bin, vis_union, tolerance_px=2.0)
        cf = compute_component_compactness_and_fill(pred_bin)
        per_scene.append({
            "scene_id": str(sc_it["scene_id"]),
            "vis_biou": float(biou), "vis_mask_iou": float(miou), "vis_dice": float(mdice),
            "vis_bf1": float(bf1), "hd95": float(hd95) if hd95 is not None else 32.0,
            "box_fill_ratio": float(cf["box_fill_ratio"]),
        })
    agg = {
        "n_syn_scenes": len(per_scene),
        "vis_biou": round(float(np.mean([r["vis_biou"] for r in per_scene])), 5),
        "vis_mask_iou": round(float(np.mean([r["vis_mask_iou"] for r in per_scene])), 5),
        "vis_dice": round(float(np.mean([r["vis_dice"] for r in per_scene])), 5),
        "vis_bf1_2px": round(float(np.mean([r["vis_bf1"] for r in per_scene])), 5),
        "hd95_px": round(float(np.mean([r["hd95"] for r in per_scene])), 3),
        "box_fill_ratio": round(float(np.mean([r["box_fill_ratio"] for r in per_scene])), 4),
    }
    return agg, per_scene


def _generate_8_figures(
    fig_dir: Path,
    *,
    ir_rows: Sequence[Mapping[str, Any]],
    frag_rows: Sequence[Mapping[str, Any]],
    aos_rows: Sequence[Mapping[str, Any]],
    pop_rows: Sequence[Mapping[str, Any]],
    syn_rows: Sequence[Mapping[str, Any]],
    align_rows: Sequence[Mapping[str, Any]],
    ms_rows: Sequence[Mapping[str, Any]],
    aos_gal: Sequence[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    def _dbox(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.5) -> None:
        for b in boxes:
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw))

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 01: Architecture Diagram
    fig, ax = plt.subplots(figsize=(14.4, 5.8), dpi=160)
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.8); ax.axis("off")
    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.09,rounding_size=0.14", fc=fc, ec=ec, lw=2.0))
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.9, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.4, color="#334155")
    def _arr(x1: float, y1: float, x2: float, y2: float, col: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.7, color=col))

    _box(0.3, 3.65, 2.5, 1.25, "Sharp LWIR Teacher View", "R0_single_view (O1..O6)\n0.0 px Aligned · TEST Locked", "#EDE9FE", "#7C3AED")
    _box(0.3, 1.35, 2.5, 1.25, "AOS Integral Student View", "10 MR-18C Modes (250 pairs/fold)\nZero-Leakage 6-Fold LOSO", "#DBEAFE", "#2563EB")
    _box(3.4, 3.65, 2.9, 1.25, "Frozen ViT-L Teacher", "SAT-493M (Arm 3–5, 7) | Web (Arm 6)\n1024-d (L6/12/18/24) · Detached", "#EDE9FE", "#7C3AED")
    _box(3.4, 1.35, 2.9, 1.25, "ViT-S Web Student (Frozen BB)", "384-d (L3/6/9/12) + Dino U-Net\n2,924,281 Trainable · UNMODIFIED", "#DBEAFE", "#2563EB")
    _box(6.9, 2.40, 3.1, 1.65, "Training-Only Bridge\n(Discarded at Inference!)", "Pyramid 4×1×1 Conv (87,520 p)\nSemantic 128→1024 GN (532,480 p)\nFG-Aware (α=4.0) + InfoNCE", "#D1FAE5", "#059669")
    _box(10.6, 2.25, 3.4, 1.95, "4-Benchmark Evaluation", "IR val600 + Fragmentation\nAOS 40-vp Strict OOF LOSO\nPOP dev200 ZS Generalization\nTier 2 Synthetic Silhouettes\n121-Sheet Workbook + W&B", "#F8FAFC", "#334155")

    _arr(2.85, 4.25, 3.35, 4.25, "#7C3AED"); _arr(2.85, 1.95, 3.35, 1.95, "#2563EB")
    _arr(6.35, 4.20, 6.85, 3.55, "#7C3AED"); _arr(6.35, 2.00, 6.85, 2.85, "#2563EB")
    _arr(10.05, 3.22, 10.55, 3.22, "#059669")
    ax.text(7.2, 5.42, "Stage 11.12D — Satellite-Pretrained Cross-Modal Teacher–Student Distillation", ha="center", fontsize=12.8, fontweight="bold", color="#0F172A")
    ax.text(7.2, 5.12, "620,000 Training-Only Projection Params · 0 Inference Overhead · Exact Official SAT vs ImageNet Normalization", ha="center", fontsize=8.6, color="#475569")
    fn = "01_architecture_diagram_stage11_12d.png"
    fig.savefig(fig_dir / fn, dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 02: IR val600 (R50, AP75, FP50)
    lbls = [r["short_label"] for r in ir_rows]
    y = np.arange(len(lbls))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.6), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    axes[0].barh(y - 0.25, [r["R50"] for r in ir_rows], 0.24, label="Recall50", color="#2563EB")
    axes[0].barh(y, [r["AP75"] for r in ir_rows], 0.24, label="AP75", color="#059669")
    axes[0].barh(y + 0.25, [r["F1_50"] for r in ir_rows], 0.24, label="F1@50", color="#7C3AED")
    axes[0].set_yticks(y); axes[0].set_yticklabels(lbls, fontsize=8.3); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("IR val600 (a64): R50, AP75 & F1@50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.3)
    axes[1].barh(y, [r["FP50_img"] for r in ir_rows], 0.56, color="#EA580C", label="Actual FP50/img")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.6, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("IR val600: Actual FP50/image", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.3)
    fig.suptitle("Stage 11.12D — ForestPersonsIR val600 (Matched a64 Across Distillation Arms)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fn = "02_ir_val600_distillation_arms.png"; fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 03: IR Body Fragmentation & FP Taxonomy
    flbls = [r["short_label"] for r in frag_rows]
    fy = np.arange(len(flbls))
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.2), sharey=True)
    axes[0].barh(fy - 0.17, [r["fragmented_gt"] for r in frag_rows], 0.32, label="Fragmented GT", color="#DC2626")
    axes[0].barh(fy + 0.17, [r["duplicate_fragment"] for r in frag_rows], 0.32, label="Duplicate Frag FP", color="#F59E0B")
    axes[0].set_yticks(fy); axes[0].set_yticklabels(flbls, fontsize=8.2); axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("IR val600: Body Fragmentation Counts", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.2)
    axes[1].barh(fy, [r["loc_error_iou10_50"] for r in frag_rows], 0.50, label="Loc Err (IoU 0.1–0.5)", color="#7C3AED")
    axes[1].barh(fy, [r["warm_glare_fp"] for r in frag_rows], 0.50, left=[r["loc_error_iou10_50"] for r in frag_rows], label="Warm Glare FP", color="#EA580C")
    axes[1].barh(fy, [r["cool_canopy_clutter_fp"] for r in frag_rows], 0.50, left=[r["loc_error_iou10_50"] + r["warm_glare_fp"] for r in frag_rows], label="Cool Canopy FP", color="#0EA5E9")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("IR val600: Mutually Exclusive FP Taxonomy", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=7.9)
    fig.suptitle("Stage 11.12D — Anti-Fragmentation & False-Positive Decomposition (FG-Aware vs Uniform)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fn = "03_ir_body_fragmentation_and_fp_taxonomy.png"; fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 04: AOS 40-vp Strict OOF LOSO
    albls = [r["short_label"] for r in aos_rows]
    ay = np.arange(len(albls))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    axes[0].barh(ay - 0.25, [r["LOSO_R25_micro"] for r in aos_rows], 0.24, label="R25 micro (a64)", color="#1D4ED8")
    axes[0].barh(ay, [r["LOSO_R25_macro"] for r in aos_rows], 0.24, label="R25 macro (ref)", color="#60A5FA")
    axes[0].barh(ay + 0.25, [r["AP50"] for r in aos_rows], 0.24, label="Strict AP50", color="#059669")
    axes[0].axvline(0.9844, color="#1D4ED8", ls=":", lw=1.2)
    axes[0].set_yticks(ay); axes[0].set_yticklabels(albls, fontsize=8.2); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("AOS 40-vp: OOF R25 & Strict AP50", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.2)
    axes[1].barh(ay - 0.16, [r["LOSO_FP25"] for r in aos_rows], 0.30, label="LOSO FP25/img", color="#EA580C")
    axes[1].barh(ay + 0.16, [r["empty_FP"] for r in aos_rows], 0.30, label="Empty-Forest FP", color="#DC2626")
    axes[1].axvline(0.425, color="#0F172A", ls="--", lw=1.6, label="0.425 FP budget")
    axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("AOS 40-vp: FP25 & Empty-Forest FP", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.1)
    fig.suptitle("Stage 11.12D — Real AOS Zenodo 4024677 (Strict Zero-Leakage OOF 6-Fold LOSO)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fn = "04_aos_40vp_strict_oof_loso.png"; fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 05: POP dev200 ZS & Tier 2 Synthetic Boundary (non-circular!)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), sharey=True)
    plbls = [r["short_label"] for r in pop_rows]
    py = np.arange(len(plbls))
    axes[0].barh(py - 0.17, [r["R50"] for r in pop_rows], 0.32, label="POP ZS R50", color="#0EA5E9")
    axes[0].barh(py + 0.17, [r["F1_50"] for r in pop_rows], 0.32, label="POP ZS F1@50", color="#1D4ED8")
    axes[0].set_yticks(py); axes[0].set_yticklabels(plbls, fontsize=8.2); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 0.55); axes[0].grid(axis="x", alpha=0.3); axes[0].set_title("POP dev200 Zero-Shot (a64)", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.2)
    s_map = {r["arm_id"]: r for r in syn_rows}
    axes[1].barh(py - 0.17, [s_map[r["arm_id"]]["vis_biou"] for r in pop_rows], 0.32, label="Tier 2 vis_BIoU (2px)", color="#059669")
    axes[1].barh(py + 0.17, [s_map[r["arm_id"]]["vis_bf1_2px"] for r in pop_rows], 0.32, label="Tier 2 vis_BF1 (2px)", color="#7C3AED")
    axes[1].set_xlim(0, 0.85); axes[1].grid(axis="x", alpha=0.3); axes[1].set_title("Tier 2 Synthetic Silhouettes (Non-Circular)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.2)
    fig.suptitle("Stage 11.12D — POP Cross-Dataset Transfer & Independent Synthetic Boundary Fidelity", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fn = "05_pop_dev200_and_tier2_synthetic_boundary.png"; fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 06: Teacher-Student OOF Feature Similarity
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    al_arms = [r for r in align_rows if r["split"] == "P_glv_N32_R35_mm"]
    x = np.arange(len(al_arms))
    for off, k, lbl, col in [(-0.30, "F4_cos", "F4", "#2563EB"), (-0.10, "F8_cos", "F8", "#059669"), (0.10, "F16_cos", "F16", "#F59E0B"), (0.30, "F32_cos", "F32", "#7C3AED")]:
        ax.bar(x + off, [float(r.get(k, 0.0)) for r in al_arms], 0.18, label=lbl, color=col)
    ax.set_xticks(x); ax.set_xticklabels([r["arm_id"] for r in al_arms], rotation=22, ha="right", fontsize=8.1)
    ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=0.3); ax.set_ylabel("Mean Pixelwise Cosine Similarity")
    ax.set_title("Stage 11.12D — Teacher–Student OOF Feature Alignment (P_glv_N32_R35_mm)", fontsize=11.8, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fn = "06_teacher_student_feature_alignment.png"; fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 07: 3-Seed Stability (Fold O6)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    if ms_rows:
        ms_arms = sorted({r["arm_id"] for r in ms_rows})
        mx = np.arange(len(ms_arms))
        for ax_i, (met, ttl) in enumerate([("ir_a64_F1_50", "IR val600 F1@50 (3 Seeds)"), ("aos_o6_R25", "AOS Fold O6 R25 (3 Seeds)")]):
            sub = [next(r for r in ms_rows if r["arm_id"] == a and r["metric"] == met) for a in ms_arms]
            means = [float(r["mean"]) for r in sub]; sds = [float(r["sd"]) for r in sub]
            axes[ax_i].bar(mx, means, yerr=sds, capsize=6, color=["#059669", "#64748B"][: len(ms_arms)], width=0.50)
            for i, (m0, s0) in enumerate(zip(means, sds)):
                axes[ax_i].text(i, m0 + s0 + 0.015, f"{m0:.3f}±{s0:.3f}", ha="center", fontsize=8.2)
            axes[ax_i].set_xticks(mx); axes[ax_i].set_xticklabels(ms_arms, fontsize=8.4)
            axes[ax_i].set_ylim(0, 1.12); axes[ax_i].grid(axis="y", alpha=0.3); axes[ax_i].set_title(ttl, fontweight="bold")
    fig.suptitle("Stage 11.12D — 3-Seed Stability Repeat (Fold O6, seeds 20261210–20261212)", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = "07_multiseed_stability_fold_o6.png"; fig.savefig(fig_dir / fn, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)

    # Fig 08: AOS Gallery (O1, O5, O6, F8)
    fig, axes = plt.subplots(len(aos_gal), 4, figsize=(14.4, 3.6 * len(aos_gal)))
    for ri, item in enumerate(aos_gal):
        axes[ri, 0].imshow(item["p0"], cmap="magma", vmin=0, vmax=1); axes[ri, 0].set_title(f"{item['scene']}: Arm 0 (NoKD)", fontsize=8.6, fontweight="bold")
        axes[ri, 1].imshow(item["p3"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("Arm 3 (SAT Feat KD)", fontsize=8.6, fontweight="bold")
        axes[ri, 2].imshow(item["p6"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("Arm 6 (Web Feat Ctrl)", fontsize=8.6, fontweight="bold")
        axes[ri, 3].imshow(item["img"], cmap="gray")
        _dbox(axes[ri, 3], item["gt"], "#22C55E", 1.5); _dbox(axes[ri, 3], item["b3"], "#FACC15", 1.5)
        axes[ri, 3].set_title(f"G=GT Y=Arm3({len(item['b3'])})", fontsize=8.6, fontweight="bold")
        for c in range(4): axes[ri, c].axis("off")
    fig.suptitle("Stage 11.12D — AOS Zenodo 4024677 OOF ProbMaps (NoKD vs SAT-Teacher vs Web-Teacher)", fontsize=11.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fn = "08_aos_oof_distillation_gallery.png"; fig.savefig(fig_dir / fn, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig); saved.append(fn)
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
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_12d_sat_cross_modal_distill.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--skip-cached", action="store_true", default=True)
    p.add_argument("--local-files-only", action="store_true", default=True)
    add_wandb_arguments(p)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    art_root = Path(args.artifact_root)
    device = select_device(args.device)

    out_dir = art_root / "outputs/stage11_12d_sat_cross_modal_distill"
    ckpt_dir = out_dir / "checkpoints"
    fcache_dir = out_dir / "feat_cache"
    fig_dir = out_dir / "figures"
    doc_dir = _REPO_ROOT / "docs/publication/stage_11_12d"
    for d in (out_dir, ckpt_dir, fcache_dir, fig_dir, doc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[0/9] Verifying 13 preserved workbooks, bibs (225/237), and 3 fixed teacher checkpoints...", flush=True)
    wb_shas = _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"])
    bib_ir = _count_bib_entries(_REPO_ROOT / "docs/literature/references.bib")
    bib_pub = _count_bib_entries(_REPO_ROOT / "docs/publication/references.bib")
    assert bib_ir == 225 and bib_pub == 237, f"Bib mismatch: {bib_ir}/{bib_pub}"

    tr_refs = cfg["teachers_and_refs"]
    vits_sha = sha256_file(art_root / tr_refs["vits16_ckpt_rel"])
    sat_sha = sha256_file(art_root / tr_refs["vitl_sat_ckpt_rel"])
    web_sha = sha256_file(art_root / tr_refs["vitl_web_ckpt_rel"])
    assert vits_sha == tr_refs["vits16_ckpt_sha256"]
    assert sat_sha == tr_refs["vitl_sat_ckpt_sha256"]
    assert web_sha == tr_refs["vitl_web_ckpt_sha256"]

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_12d_sat_cross_modal_distill",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_12d",
            tags=("publication", "stage-11-12d", "vitl-sat493m", "distillation", "loso", "cross-dim"),
        ),
        config={
            "stage": "11.12D", "device": str(device), "epochs": cfg["training"]["epochs"],
            "alpha_fg": cfg["training"]["alpha_fg"], "seed": cfg["training"]["seed"],
            "frozen_winner_changed": False, "protected_test_accessed": False,
        },
        job_type="train_distill",
    )
    wandb_step = [0]

    try:
        from forestpersons.mr29_multiview_multimodal_simulation import generate_paired_rgb_thermal_scene
        from forestpersons.segmentation.boundary_occlusion import render_synthetic_silhouette_benchmark
        from forestpersons.segmentation.vitl_dino_unet import build_dino_unet_from_spec, get_backbone_spec
        from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context
        from scripts.run_phase16c6_dino_unet_thermal import ThermalMaskDataset
        from scripts.run_phase16c7_dino_unet_calibration import load_eval_gt_with_sequences

        def _load_ir_split(ir_root: Path, split: str, mask_mode: str, hflip: bool = False) -> tuple[np.ndarray, np.ndarray]:
            ds = ThermalMaskDataset(ir_root, split, mask_mode=mask_mode, training=False, seed=int(cfg["training"]["seed"]))
            n = len(ds)
            imgs = np.empty((n, 3, 256, 320), dtype=np.float32)
            masks = np.empty((n, 1, 256, 320), dtype=np.float32)
            for i in range(n):
                it = ds[i]
                im = it["image"].numpy()
                mk = it["mask"].numpy()
                if hflip:
                    im = im[:, :, ::-1].copy()
                    mk = mk[:, :, ::-1].copy()
                imgs[i] = im
                masks[i] = mk
            return imgs, masks

        print("[1/9] Loading datasets & caching exact FP32 frozen semantic grids...", flush=True)
        ir_root = art_root / cfg["datasets"]["ir_dataset_rel"]
        tr_imgs_o, tr_masks_o = _load_ir_split(ir_root, "train", "thermal_pseudo_mask", hflip=False)
        tr_imgs_f, tr_masks_f = _load_ir_split(ir_root, "train", "thermal_pseudo_mask", hflip=True)
        ca_imgs, ca_masks = _load_ir_split(ir_root, "calibration", "thermal_pseudo_mask", hflip=False)
        va_imgs, _ = _load_ir_split(ir_root, "val", "box_mask", hflip=False)

        cal_iids, cal_gt_i, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_iids, val_gt_i, _, val_seq_i = load_eval_gt_with_sequences(ir_root, "val")
        ir_cal_ids = [str(x) for x in cal_iids]
        ir_val_ids = [str(x) for x in val_iids]
        ir_cal_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in cal_gt_i.items()}
        ir_val_gt = {str(k): [EvaluationGroundTruth(str(g.image_id), g.annotation_id, list(g.box), g.visibility_level) for g in v] for k, v in val_gt_i.items()}
        ir_val_seq = {str(k): str(v) for k, v in val_seq_i.items()}
        ir_cal_sz = {str(int(m["image_id"])): (int(m["source_width"]), int(m["source_height"])) for m in [ThermalMaskDataset(ir_root, "calibration", mask_mode="thermal_pseudo_mask", training=False, seed=20261210)[i] for i in range(len(ca_imgs))]}
        ir_val_sz = {str(int(m["image_id"])): (int(m["source_width"]), int(m["source_height"])) for m in [ThermalMaskDataset(ir_root, "val", mask_mode="box_mask", training=False, seed=20261210)[i] for i in range(len(va_imgs))]}
        ir_val_gray = {ir_val_ids[i]: va_imgs[i, 0] for i in range(len(va_imgs))}

        # Paired MR-18C (O1..O6, 30 R0 views x 10 modes = 300 pairs; TEST & F8/F10 excluded!)
        recon_root = art_root / cfg["datasets"]["mr18c_recon_rel"]
        r0_files = sorted(p.name for p in (recon_root / "R0_single_view").glob("*.png") if p.name.split("_")[1] in POSITIVE_AOS_SCENES)
        assert len(r0_files) == 30, f"Expected 30 O1..O6 R0 views, got {len(r0_files)}"
        r0_imgs = np.stack([_load_gray_rgb_320(recon_root / "R0_single_view" / fn) for fn in r0_files], axis=0)
        pair_imgs_list: list[np.ndarray] = []
        pair_meta: list[dict[str, Any]] = []
        for r_idx, fn in enumerate(r0_files):
            sc = fn.split("_")[1]
            for mode in CANONICAL_AOS_DISTILL_MODES:
                pair_imgs_list.append(_load_gray_rgb_320(recon_root / mode / fn))
                pair_meta.append({"r0_idx": r_idx, "scene": sc, "mode": mode, "file_name": fn})
        pair_imgs_aos = np.stack(pair_imgs_list, axis=0)
        pair_r0_map = np.asarray([m["r0_idx"] for m in pair_meta], dtype=np.int64)

        # Real AOS 40 non-TEST viewpoints (1,594 unique src frames)
        vp_list, th_frame_u8, K_aos = _load_aos_40vp_context(art_root)
        for v in vp_list:
            assert_stage11_12b_split_allowed(str(v["split"]), str(v["scene"]))
        src_keys = sorted(th_frame_u8.keys())
        aos_src_imgs = np.stack([
            np.stack([np.asarray(Image.fromarray(th_frame_u8[k], mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0] * 3, axis=0)
            for k in src_keys
        ], axis=0)
        aos_src_sz = {k: (512, 512) for k in src_keys}

        # POP dev200
        pop_dev = _load_pop_split(art_root, cfg["datasets"], cfg["datasets"]["pop_dev_split"])

        # Tier 2 Independent Synthetic MR-29 Silhouettes (16 scenes: occ 0/20/40/60 x 4 seeds, ref views)
        syn_scenes: list[dict[str, Any]] = []
        syn_imgs_list: list[np.ndarray] = []
        s_idx = 0
        for occ in (0.0, 0.2, 0.4, 0.6):
            for k in range(4):
                sid = f"occ{int(round(occ*100)):02d}_s{k}"
                paired = generate_paired_rgb_thermal_scene(
                    scene_id=sid, seed=20261224 + s_idx * 31, target_occ_nominal=occ,
                    altitude_m=35.0, fov_deg=50.0, aperture_radius_m=5.5, num_views=16,
                    num_persons=3, person_pose="lying", person_contrast="warm", img_w=512, img_h=512,
                )
                ren = render_synthetic_silhouette_benchmark(paired, view_indices=[paired.base_scene.ref_idx])
                u8 = ren["th_views_u8"][paired.base_scene.ref_idx]
                g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                syn_imgs_list.append(np.stack([g, g, g], axis=0))
                syn_scenes.append({"scene_id": sid, "occ": occ, "ren": ren})
                s_idx += 1
        syn_imgs = np.stack(syn_imgs_list, axis=0)

        # ---- Build frozen ViT-S backbone & extract all ViT-S semantic grids ----
        spec_vits = get_backbone_spec("vits16_lvd1689m")
        vits_ref, _ = build_dino_unet_from_spec("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        pl_v = torch.load(art_root / tr_refs["vits16_ckpt_rel"], map_location="cpu", weights_only=False)
        vits_ref.load_trainable_state_dict(pl_v["trainable_state"] if "trainable_state" in pl_v else pl_v)
        vits_ref.to(device).eval()
        shared_vits_bb = vits_ref.backbone

        # Parity check: non-invasive helper vs encode_from_semantic_grids
        with torch.inference_mode():
            xb0 = torch.from_numpy(r0_imgs[:2]).to(device=device, dtype=torch.float32)
            gs0 = vits_ref.extract_semantic_grids(xb0)
            f_ref = vits_ref.encode_from_semantic_grids(xb0, gs0)
            _, f_hlp = encode_with_adapter_features_from_semantic_grids(vits_ref, xb0, gs0)
            parity_diff = max(float((a - b).abs().max().cpu().item()) for a, b in zip(f_ref, f_hlp))
            assert parity_diff == 0.0, f"Helper parity failed: {parity_diff}"

        g_vs_tr_o = _extract_grids_cached(vits_ref, tr_imgs_o, 384, fcache_dir / "vs_ir_tr_o.npy", device, label="ViT-S IR tr_o")
        g_vs_tr_f = _extract_grids_cached(vits_ref, tr_imgs_f, 384, fcache_dir / "vs_ir_tr_f.npy", device, label="ViT-S IR tr_f")
        g_vs_ca = _extract_grids_cached(vits_ref, ca_imgs, 384, fcache_dir / "vs_ir_ca.npy", device, label="ViT-S IR cal")
        g_vs_va = _extract_grids_cached(vits_ref, va_imgs, 384, fcache_dir / "vs_ir_va.npy", device, label="ViT-S IR val")
        g_vs_pair = _extract_grids_cached(vits_ref, pair_imgs_aos, 384, fcache_dir / "vs_pair300.npy", device, label="ViT-S pairs 300")
        g_vs_aos = _extract_grids_cached(vits_ref, aos_src_imgs, 384, fcache_dir / "vs_aos_src.npy", device, label="ViT-S AOS src")
        g_vs_pop = _extract_grids_cached(vits_ref, pop_dev["imgs"], 384, fcache_dir / "vs_pop_dev.npy", device, label="ViT-S POP dev")
        g_vs_syn = _extract_grids_cached(vits_ref, syn_imgs, 384, fcache_dir / "vs_syn16.npy", device, label="ViT-S syn 16")

        # Keep ViT-S teacher predictions on 30 R0 views for Arm 1/2 feature alignment eval
        def _precompute_teacher(model: Any, r0_in: np.ndarray, r0_grids: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
            fapm_l: list[list[np.ndarray]] = [[], [], [], []]
            sem_l: list[list[np.ndarray]] = [[], [], [], []]
            prob_l: list[np.ndarray] = []
            model.eval()
            with torch.inference_mode():
                for i0 in range(0, len(r0_in), 10):
                    xb = torch.from_numpy(r0_in[i0 : i0 + 10]).to(device=device, dtype=torch.float32)
                    gb = torch.from_numpy(r0_grids[i0 : i0 + 10]).to(device=device, dtype=torch.float32)
                    fs = model.encode_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
                    lg = _decode_from_fapm(model, fs, (256, 320))
                    prob_l.append(torch.sigmoid(lg).cpu().numpy().astype(np.float32))
                    for s in range(4):
                        fapm_l[s].append(fs[s].cpu().numpy().astype(np.float32))
                        sem_l[s].append(gb[:, s].cpu().numpy().astype(np.float32))
            return [np.concatenate(fapm_l[s], axis=0) for s in range(4)], [np.concatenate(sem_l[s], axis=0) for s in range(4)], np.concatenate(prob_l, axis=0)

        g_vs_r0 = _extract_grids_cached(vits_ref, r0_imgs, 384, fcache_dir / "vs_r0_30.npy", device, label="ViT-S R0")
        t_vs_fapm_r0, _, _ = _precompute_teacher(vits_ref, r0_imgs, g_vs_r0)

        # ---- Build ViT-L SAT-493M teacher (SAT norm!) ----
        spec_sat = get_backbone_spec("vitl16_sat493m")
        t_sat, _ = build_dino_unet_from_spec("vitl16_sat493m", local_files_only=args.local_files_only, verify_cache=False)
        pl_s = torch.load(art_root / tr_refs["vitl_sat_ckpt_rel"], map_location="cpu", weights_only=False)
        t_sat.load_trainable_state_dict(pl_s["trainable_state"] if "trainable_state" in pl_s else pl_s)
        t_sat.to(device).eval()
        shared_sat_bb = t_sat.backbone
        g_sat_r0 = _extract_grids_cached(t_sat, r0_imgs, 1024, fcache_dir / "sat_r0_30.npy", device, batch_size=8, label="SAT R0 30")
        t_sat_fapm_r0, t_sat_sem_r0, t_sat_probs_r0 = _precompute_teacher(t_sat, r0_imgs, g_sat_r0)

        # SAT grids for optional Arm 7 (SAT -> SAT fold O6) — mmap to save ~12 GB unified RAM
        g_sat_tr_o = _extract_grids_cached(t_sat, tr_imgs_o, 1024, fcache_dir / "sat_ir_tr_o.npy", device, batch_size=8, label="SAT IR tr_o", mmap_on_hit=True)
        g_sat_tr_f = _extract_grids_cached(t_sat, tr_imgs_f, 1024, fcache_dir / "sat_ir_tr_f.npy", device, batch_size=8, label="SAT IR tr_f", mmap_on_hit=True)
        g_sat_ca = _extract_grids_cached(t_sat, ca_imgs, 1024, fcache_dir / "sat_ir_ca.npy", device, batch_size=8, label="SAT IR cal", mmap_on_hit=True)
        g_sat_va = _extract_grids_cached(t_sat, va_imgs, 1024, fcache_dir / "sat_ir_va.npy", device, batch_size=8, label="SAT IR val", mmap_on_hit=True)
        g_sat_pair = _extract_grids_cached(t_sat, pair_imgs_aos, 1024, fcache_dir / "sat_pair300.npy", device, batch_size=8, label="SAT pairs 300", mmap_on_hit=True)
        g_sat_aos = _extract_grids_cached(t_sat, aos_src_imgs, 1024, fcache_dir / "sat_aos_src.npy", device, batch_size=8, label="SAT AOS src", mmap_on_hit=True)
        g_sat_pop = _extract_grids_cached(t_sat, pop_dev["imgs"], 1024, fcache_dir / "sat_pop_dev.npy", device, batch_size=8, label="SAT POP dev", mmap_on_hit=True)
        g_sat_syn = _extract_grids_cached(t_sat, syn_imgs, 1024, fcache_dir / "sat_syn16.npy", device, batch_size=8, label="SAT syn 16", mmap_on_hit=True)

        # Free SAT model from MPS until Arm 7 needs it
        t_sat.cpu()
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # ---- Build ViT-L Web teacher (ImageNet norm!) ----
        t_web, _ = build_dino_unet_from_spec("vitl16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        pl_w = torch.load(art_root / tr_refs["vitl_web_ckpt_rel"], map_location="cpu", weights_only=False)
        t_web.load_trainable_state_dict(pl_w["trainable_state"] if "trainable_state" in pl_w else pl_w)
        t_web.to(device).eval()
        g_web_r0 = _extract_grids_cached(t_web, r0_imgs, 1024, fcache_dir / "web_r0_30.npy", device, batch_size=8, label="Web R0 30")
        t_web_fapm_r0, t_web_sem_r0, t_web_probs_r0 = _precompute_teacher(t_web, r0_imgs, g_web_r0)
        del t_web
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # [2/9] Train Stage 11.12D Arms (zero-leakage 6-fold scene-disjoint LOSO)
        print("[2/9] Training Stage 11.12D Arms (3, 3u, 4, 5, 6, 7_O6)...", flush=True)
        cfg_tr = cfg["training"]
        seed0 = int(cfg_tr["seed"])
        trained_states: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        arch_rows: list[dict[str, Any]] = []
        train_timing: dict[str, float] = {}

        for aid, acfg in cfg["arms"].items():
            is_sat_stu = (acfg["student"] == "vitl_sat")
            if is_sat_stu:
                t_sat.to(device).eval()
            stu_bb = shared_sat_bb if is_sat_stu else shared_vits_bb
            stu_sp = spec_sat if is_sat_stu else spec_vits
            use_sem = float(acfg["lambda_sem"]) > 0.0 or float(acfg["lambda_sem_ctr"]) > 0.0
            if acfg["teacher"] == "vitl_sat":
                tf_r0, ts_r0, tp_r0 = t_sat_fapm_r0, t_sat_sem_r0, t_sat_probs_r0
            else:
                tf_r0, ts_r0, tp_r0 = t_web_fapm_r0, t_web_sem_r0, t_web_probs_r0

            tot_t = 0.0
            for fold in acfg["folds"]:
                tr_scenes = verify_fold_disjointness([s for s in POSITIVE_AOS_SCENES if s != fold], fold)
                p_idxs = [i for i, m in enumerate(pair_meta) if m["scene"] in tr_scenes]
                st, _, dt, b_info = _train_distill_fold(
                    arm_id=aid, fold_tag=fold, seed=seed0,
                    student_backbone=stu_bb, student_spec=stu_sp,
                    teacher_embed_dim=1024, use_semantic_bridge=use_sem,
                    lambda_feat=float(acfg["lambda_feat"]), lambda_sem=float(acfg["lambda_sem"]),
                    lambda_ctr=float(acfg["lambda_ctr"]), lambda_sem_ctr=float(acfg["lambda_sem_ctr"]),
                    alpha_fg=float(acfg["alpha_fg"]),
                    tr_imgs_o=tr_imgs_o, tr_masks_o=tr_masks_o, tr_grids_o=(g_sat_tr_o if is_sat_stu else g_vs_tr_o),
                    tr_imgs_f=tr_imgs_f, tr_masks_f=tr_masks_f, tr_grids_f=(g_sat_tr_f if is_sat_stu else g_vs_tr_f),
                    ca_imgs=ca_imgs, ca_masks=ca_masks, ca_grids=(g_sat_ca if is_sat_stu else g_vs_ca),
                    pair_imgs_aos=pair_imgs_aos, pair_grids_aos=(g_sat_pair if is_sat_stu else g_vs_pair),
                    t_r0_fapm=tf_r0, t_r0_sem=ts_r0, t_r0_probs=tp_r0, pair_r0_map=pair_r0_map, pair_indices=p_idxs,
                    ckpt_path=ckpt_dir / f"{aid}_fold_{fold}_s{seed0}.pt",
                    hist_path=ckpt_dir / f"{aid}_fold_{fold}_s{seed0}.hist.json",
                    cfg_tr=cfg_tr, device=device, skip_cached=args.skip_cached,
                    tracker=tracker, wandb_step=wandb_step, log_to_wandb=(fold == "O6"),
                )
                trained_states[(aid, fold)] = st
                tot_t += dt
            if is_sat_stu:
                t_sat.cpu()
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()
            train_timing[aid] = round(tot_t / max(len(acfg["folds"]), 1), 2)
            arch_rows.append({
                "arm_id": aid, "teacher": acfg["teacher"], "student": acfg["student"],
                "n_folds": len(acfg["folds"]), "student_embed_dim": stu_sp.hidden_size, "teacher_embed_dim": 1024,
                "student_trainable_params": sum(v.numel() for v in st.values()),
                **b_info, "alpha_fg": acfg["alpha_fg"],
                "lambda_feat": acfg["lambda_feat"], "lambda_sem": acfg["lambda_sem"],
                "lambda_ctr": acfg["lambda_ctr"], "lambda_sem_ctr": acfg["lambda_sem_ctr"],
                "mean_fold_train_sec": train_timing[aid],
            })

        # [3/9] Load reused Arm 0/1/2 + Evaluate all arms across IR, AOS, POP, Tier 2 Syn, Feature Alignment
        print("[3/9] Loading reused Arm 0, Arm 1, Arm 2 & running full 4-benchmark evaluation...", flush=True)
        arm0_st = torch.load(art_root / cfg["reused_distill_refs"]["arm0_rel"], map_location="cpu", weights_only=False)
        arm0_st = arm0_st["trainable_state"] if "trainable_state" in arm0_st else arm0_st
        for sc in POSITIVE_AOS_SCENES:
            p1 = torch.load(art_root / cfg["reused_distill_refs"]["arm1_dir_rel"] / f"arm1_feat_kd_fold_{sc}.pt", map_location="cpu", weights_only=False)
            trained_states[("arm1_feat_kd", sc)] = p1["trainable_state"] if "trainable_state" in p1 else p1
            p2 = torch.load(art_root / cfg["reused_distill_refs"]["arm2_dir_rel"] / f"arm2_contrastive_kd_fold_{sc}.pt", map_location="cpu", weights_only=False)
            trained_states[("arm2_ctr_kd", sc)] = p2["trainable_state"] if "trainable_state" in p2 else p2
        trained_states[("vits16_16c7_ref", "all")] = pl_v["trainable_state"] if "trainable_state" in pl_v else pl_v
        trained_states[("arm0_nodistill", "all")] = arm0_st

        eval_arms = [
            ("vits16_16c7_ref", "Ref: ViT-S 16C.7 (Frozen)", "all", False),
            ("arm0_nodistill", "Arm 0: No-KD ViT-S (11.6)", "all", False),
            ("arm1_feat_kd", "Arm 1: ViT-S Feat KD (11.6)", "loso", False),
            ("arm2_ctr_kd", "Arm 2: ViT-S Ctr KD (11.7)", "loso", False),
            ("arm3_sat_feat_kd", "Arm 3: SAT→ViT-S Feat (FG)", "loso", False),
            ("arm3u_sat_feat_uniform", "Arm 3u: SAT→ViT-S Unif (O6)", "O6", False),
            ("arm4_sat_ctr_kd", "Arm 4: SAT→ViT-S Ctr (FG)", "loso", False),
            ("arm5_sat_combined_kd", "Arm 5: SAT→ViT-S Comb (FG)", "loso", False),
            ("arm6_web_feat_ctrl", "Arm 6: Web→ViT-S Ctrl (FG)", "loso", False),
            ("arm7_sat_to_sat_o6", "Arm 7: SAT→SAT Pilot (O6)", "O6", True),
        ]

        ir_rows: list[dict[str, Any]] = []
        ir_ev_map: dict[str, dict[str, Any]] = {}
        frag_rows: list[dict[str, Any]] = []
        aos_rows: list[dict[str, Any]] = []
        aos_ev_map: dict[str, dict[str, Any]] = {}
        aos_scene_rows: list[dict[str, Any]] = []
        pop_rows: list[dict[str, Any]] = []
        pop_ev_map: dict[str, dict[str, Any]] = {}
        syn_rows: list[dict[str, Any]] = []
        syn_per_scene_map: dict[str, list[dict[str, float]]] = {}
        align_rows: list[dict[str, Any]] = []
        gal_probs: dict[str, dict[str, np.ndarray]] = {}

        ev_A_ref: dict[str, Any] | None = None
        eval_vits_model = _build_fresh_student(shared_vits_bb, spec_vits).to(device).eval()

        for aid, lbl, mode, is_sat in eval_arms:
            if is_sat:
                t_sat.to(device).eval()
            mod = t_sat if is_sat else eval_vits_model
            g_ca = g_sat_ca if is_sat else g_vs_ca
            g_va = g_sat_va if is_sat else g_vs_va
            g_ao = g_sat_aos if is_sat else g_vs_aos
            g_po = g_sat_pop if is_sat else g_vs_pop
            g_sy = g_sat_syn if is_sat else g_vs_syn
            g_pr = g_sat_pair if is_sat else g_vs_pair

            # OOF AOS predictions (positive vps use held-out fold model; empty F8/F10 use O6 / all)
            rep_fold = "all" if mode == "all" else "O6"
            oof_mv_preds: dict[str, list[EvaluationPrediction]] = {}
            empty_clutter_acc: list[dict[str, float]] = []

            if mode == "loso":
                for sc in POSITIVE_AOS_SCENES:
                    mod.load_trainable_state_dict(trained_states[(aid, sc)])
                    sc_vps = [v for v in vp_list if v["scene"] == sc]
                    sc_fks = sorted({f"{v['scene']}:{fi:04d}" for v in sc_vps for fi in v["view_indices"]})
                    sc_idx = [src_keys.index(fk) for fk in sc_fks]
                    p_sc = _infer_probs_from_grids(mod, aos_src_imgs[sc_idx], g_ao[sc_idx], device, batch_size=16)
                    pm_d = {fk: p_sc[i] for i, fk in enumerate(sc_fks)}
                    dd = extract_dets_from_prob_dict(pm_d, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
                    oof_mv_preds.update(_build_mv_from_src_dets(sc_vps, K_aos, dd, conf_floor=0.50, rescue_thr=0.995))

            # Representative fold (O6 or all) for IR, POP, Syn, Alignment, empty F8/F10
            mod.load_trainable_state_dict(trained_states[(aid, rep_fold)])
            p_ir_ca = _infer_probs_from_grids(mod, ca_imgs, g_ca, device, batch_size=16)
            p_ir_va = _infer_probs_from_grids(mod, va_imgs, g_va, device, batch_size=16)
            p_pop = _infer_probs_from_grids(mod, pop_dev["imgs"], g_po, device, batch_size=16)
            p_syn = _infer_probs_from_grids(mod, syn_imgs, g_sy, device, batch_size=16)

            if mode != "loso":
                # Single-fold arms evaluate full 40-vp AOS using rep_fold (note O6 explicitly for Arm 3u / Arm 7!)
                p_all_ao = _infer_probs_from_grids(mod, aos_src_imgs, g_ao, device, batch_size=16)
                pm_all = {k: p_all_ao[i] for i, k in enumerate(src_keys)}
                dd_all = extract_dets_from_prob_dict(pm_all, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
                oof_mv_preds.update(_build_mv_from_src_dets(vp_list, K_aos, dd_all, conf_floor=0.50, rescue_thr=0.995))
            else:
                emp_vps = [v for v in vp_list if v["is_empty"]]
                emp_fks = sorted({f"{v['scene']}:{fi:04d}" for v in emp_vps for fi in v["view_indices"]})
                emp_idx = [src_keys.index(fk) for fk in emp_fks]
                p_emp = _infer_probs_from_grids(mod, aos_src_imgs[emp_idx], g_ao[emp_idx], device, batch_size=16)
                pm_emp = {fk: p_emp[i] for i, fk in enumerate(emp_fks)}
                dd_emp = extract_dets_from_prob_dict(pm_emp, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
                oof_mv_preds.update(_build_mv_from_src_dets(emp_vps, K_aos, dd_emp, conf_floor=0.50, rescue_thr=0.995))
                for fk in emp_fks[:40]:
                    empty_clutter_acc.append(decompose_empty_forest_clutter(pm_emp[fk], aos_src_imgs[src_keys.index(fk), 0]))

            if aid in ("arm0_nodistill", "arm3_sat_feat_kd", "arm6_web_feat_ctrl"):
                gal_probs[aid] = {}
                for sc in ("O1", "O5", "O6", "F8"):
                    v = next(x for x in vp_list if x["scene"] == sc)
                    fk = str(v["ref_fkey"])
                    idx_k = src_keys.index(fk)
                    gal_probs[aid][sc] = _infer_probs_from_grids(mod, aos_src_imgs[idx_k : idx_k + 1], g_ao[idx_k : idx_k + 1], device, batch_size=1)[0]

            # Evaluate AOS 40-vp
            ev_a = evaluate_40vp_dual_loso(vp_list, oof_mv_preds, baseline_op_preds=(ev_A_ref["op_preds"] if ev_A_ref else None), fp_budget=0.425)
            if aid == "vits16_16c7_ref":
                ev_A_ref = evaluate_40vp_dual_loso(vp_list, oof_mv_preds, baseline_op_preds=ev_a["op_preds"], fp_budget=0.425)
                ev_a = ev_A_ref
            aos_ev_map[aid] = ev_a
            aos_rows.append({
                "arm_id": aid, "short_label": lbl, "eval_mode": ("strict_oof_loso" if mode == "loso" else f"fold_{rep_fold}"),
                "LOSO_R25_micro": ev_a["LOSO_R25_micro"], "LOSO_R25_macro": ev_a["LOSO_R25_macro"],
                "LOSO_R50": ev_a["LOSO_R50"], "LOSO_P25_micro": ev_a["LOSO_P25_micro"], "LOSO_F1_25": ev_a["LOSO_F1_25"],
                "LOSO_FP25": ev_a["LOSO_FP25"], "fp_budget_ok": ev_a["fp_budget_ok"],
                "empty_FP": ev_a["empty_FP"], "F8_FP": ev_a["F8_FP"], "F10_FP": ev_a["F10_FP"],
                "FROC25_0425": ev_a["FROC25_0425"], "FROC50_0425": ev_a["FROC50_0425"],
                "AP": ev_a["AP"], "AP25": ev_a["AP25"], "AP50": ev_a["AP50"], "AP75": ev_a["AP75"],
                "mean_empty_warm_comps": round(float(np.mean([c["warm_hotspot_comps"] for c in empty_clutter_acc])), 3) if empty_clutter_acc else "",
                "mean_empty_cool_comps": round(float(np.mean([c["cool_canopy_comps"] for c in empty_clutter_acc])), 3) if empty_clutter_acc else "",
            })
            for sc in POS_SCENES:
                aos_scene_rows.append({"arm_id": aid, "short_label": lbl, "scene": sc, **ev_a["per_scene"][sc]})

            # Evaluate IR val600 (matched a64) + Body Fragmentation Taxonomy
            ir_va_d = {ir_val_ids[i]: p_ir_va[i] for i in range(len(ir_val_ids))}
            ir_dets = extract_dets_from_prob_dict(ir_va_d, ir_val_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
            ir_preds = {k: _dicts_to_preds(k, ir_dets[k]) for k in ir_val_ids}
            ev_ir = evaluate_single_frame_suite(ir_val_ids, ir_val_gt, ir_preds, conf_threshold=0.99, primary_iou=0.50, fp_budget=0.425, group_by_id=ir_val_seq)
            ir_ev_map[aid] = ev_ir
            ir_rows.append({
                "arm_id": aid, "short_label": lbl, "fold_rep": rep_fold,
                "R25": ev_ir["R25"], "R50": ev_ir["R50"], "R75": ev_ir["R75"],
                "P50": ev_ir["P50"], "F1_50": ev_ir["F1_50"], "FP50_img": ev_ir["FP50_img"],
                "fp_budget_ok": ev_ir["fp_budget_ok"], "FROC25_0425": ev_ir["FROC25_0425"], "FROC50_0425": ev_ir["FROC50_0425"],
                "AP": ev_ir["AP"], "AP25": ev_ir["AP25"], "AP50": ev_ir["AP50"], "AP75": ev_ir["AP75"],
                "R20": ev_ir["vis_recalls"].get("R20", 0.0), "R40": ev_ir["vis_recalls"].get("R40", 0.0),
                "R70": ev_ir["vis_recalls"].get("R70", 0.0), "R100": ev_ir["vis_recalls"].get("R100", 0.0),
            })
            # Fragmentation & FP taxonomy across all 600 IR images
            tot_tax = defaultdict(int)
            per_img_frag: dict[str, float] = {}
            for iid in ir_val_ids:
                sw_i, sh_i = ir_val_sz[iid]
                sx_i, sy_i = 320.0 / max(float(sw_i), 1.0), 256.0 / max(float(sh_i), 1.0)
                gt_320 = [[g.box[0] * sx_i, g.box[1] * sy_i, g.box[2] * sx_i, g.box[3] * sy_i] for g in ir_val_gt[iid]]
                pr_320 = [([d["box"][0] * sx_i, d["box"][1] * sy_i, d["box"][2] * sx_i, d["box"][3] * sy_i], d["confidence"]) for d in ir_dets[iid]]
                tax = decompose_ir_detection_errors(
                    gt_320,
                    pr_320,
                    ir_val_gray[iid], score_thr=0.99, iou_match=0.50,
                )
                for k, val in tax.items():
                    tot_tax[k] += int(val)
                per_img_frag[iid] = float(tax["fragmented_gt"] + tax["duplicate_fragment"])
            ev_ir["per_img_frag"] = per_img_frag
            frag_rows.append({"arm_id": aid, "short_label": lbl, **dict(tot_tax)})

            # Evaluate POP dev200 ZS (a64)
            pop_d = {pop_dev["keys"][i]: p_pop[i] for i in range(len(pop_dev["keys"]))}
            pop_dets = extract_dets_from_prob_dict(pop_d, dict(zip(pop_dev["keys"], pop_dev["sizes"])), mask_threshold=0.30, min_area=64, score_agg="p90")
            pop_preds = {k: _dicts_to_preds(k, pop_dets[k]) for k in pop_dev["keys"]}
            ev_p = evaluate_single_frame_suite(pop_dev["keys"], pop_dev["gt_by_id"], pop_preds, conf_threshold=0.99, primary_iou=0.50, fp_budget=0.425, group_by_id=pop_dev["flight_by_id"])
            pop_ev_map[aid] = ev_p
            pop_rows.append({
                "arm_id": aid, "short_label": lbl, "fold_rep": rep_fold,
                "R25": ev_p["R25"], "R50": ev_p["R50"], "P50": ev_p["P50"], "F1_50": ev_p["F1_50"],
                "FP50_img": ev_p["FP50_img"], "fp_budget_ok": ev_p["fp_budget_ok"],
                "FROC25_0425": ev_p["FROC25_0425"], "FROC50_0425": ev_p["FROC50_0425"],
                "AP": ev_p["AP"], "AP50": ev_p["AP50"], "AP75": ev_p["AP75"],
            })

            # Tier 2 Independent Synthetic Boundary Evaluation (zero Otsu GT!)
            s_agg, s_list = _eval_tier2_synthetic(p_syn, syn_scenes, mask_thr=0.30)
            syn_per_scene_map[aid] = s_list
            syn_rows.append({"arm_id": aid, "short_label": lbl, "fold_rep": rep_fold, **s_agg})

            # Teacher-Student OOF Feature Alignment on P_glv_N32_R35_mm (held-out O6)
            o6_idx = [i for i, m in enumerate(pair_meta) if m["scene"] == "O6" and m["mode"] == "P_glv_N32_R35_mm"]
            with torch.inference_mode():
                xa = torch.from_numpy(pair_imgs_aos[o6_idx]).to(device=device, dtype=torch.float32)
                ga = torch.from_numpy(g_pr[o6_idx]).to(device=device, dtype=torch.float32)
                sf_o = mod.encode_from_semantic_grids(xa, [ga[:, li] for li in range(4)])
                ref_f = (
                    t_sat_fapm_r0
                    if ("sat" in aid or aid == "arm7_sat_to_sat_o6")
                    else (t_web_fapm_r0 if aid == "arm6_web_feat_ctrl" else t_vs_fapm_r0)
                )
                t_ref_lbl = (
                    "vitl_sat"
                    if ("sat" in aid or aid == "arm7_sat_to_sat_o6")
                    else ("vitl_web" if aid == "arm6_web_feat_ctrl" else "vits_web")
                )
                tf_o = [torch.from_numpy(ref_f[s][pair_r0_map[o6_idx]]).to(device=device, dtype=torch.float32) for s in range(4)]
                am = compute_feature_alignment_metrics(sf_o, tf_o)
            align_rows.append({
                "arm_id": aid, "split": "P_glv_N32_R35_mm", "teacher_ref": t_ref_lbl,
                "F4_cos": am["F4"]["cos_sim_mean"], "F8_cos": am["F8"]["cos_sim_mean"],
                "F16_cos": am["F16"]["cos_sim_mean"], "F32_cos": am["F32"]["cos_sim_mean"],
            })
            print(f"  [eval] {aid:24s} | IR R50={ev_ir['R50']:.4f} FP={ev_ir['FP50_img']:.3f} frag={tot_tax['fragmented_gt']:2d} | AOS R25m={ev_a['LOSO_R25_micro']:.4f} AP50={ev_a['AP50']:.4f} FP={ev_a['LOSO_FP25']:.3f} | POP R50={ev_p['R50']:.4f} | synBIoU={s_agg['vis_biou']:.4f}", flush=True)
            if is_sat:
                t_sat.cpu()
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()

        # [4/9] 3-Seed Stability Repeat (Fold O6: best SAT arm vs Arm 6 Web Control)
        print("[4/9] Running 3-seed stability repeat on fold O6 (seeds 20261210/11/12)...", flush=True)
        # Choose best SAT arm (3, 4, 5) by mean of IR F1@50 and AOS LOSO R25_micro
        best_sat_aid = max(
            ("arm3_sat_feat_kd", "arm4_sat_ctr_kd", "arm5_sat_combined_kd"),
            key=lambda a: 0.5 * (ir_ev_map[a]["F1_50"] + aos_ev_map[a]["LOSO_R25_micro"]),
        )
        o6_vps = [v for v in vp_list if v["scene"] == "O6"]
        o6_fks = sorted({f"{v['scene']}:{fi:04d}" for v in o6_vps for fi in v["view_indices"]})
        o6_idx_aos = [src_keys.index(fk) for fk in o6_fks]
        ms_per_seed: list[dict[str, Any]] = []
        ms_summary_rows: list[dict[str, Any]] = []
        tr_o6_scenes = verify_fold_disjointness([s for s in POSITIVE_AOS_SCENES if s != "O6"], "O6")
        p_o6_idxs = [i for i, m in enumerate(pair_meta) if m["scene"] in tr_o6_scenes]

        for aid in (best_sat_aid, "arm6_web_feat_ctrl"):
            acfg = cfg["arms"][aid]
            tf_r0, ts_r0, tp_r0 = (t_sat_fapm_r0, t_sat_sem_r0, t_sat_probs_r0) if acfg["teacher"] == "vitl_sat" else (t_web_fapm_r0, t_web_sem_r0, t_web_probs_r0)
            vals_f1: list[float] = []
            vals_r25: list[float] = []
            for sd in cfg_tr["multiseed_seeds"]:
                st, _, _, _ = _train_distill_fold(
                    arm_id=aid, fold_tag="O6", seed=int(sd),
                    student_backbone=shared_vits_bb, student_spec=spec_vits,
                    teacher_embed_dim=1024, use_semantic_bridge=(float(acfg["lambda_sem"]) > 0.0 or float(acfg["lambda_sem_ctr"]) > 0.0),
                    lambda_feat=float(acfg["lambda_feat"]), lambda_sem=float(acfg["lambda_sem"]),
                    lambda_ctr=float(acfg["lambda_ctr"]), lambda_sem_ctr=float(acfg["lambda_sem_ctr"]),
                    alpha_fg=float(acfg["alpha_fg"]),
                    tr_imgs_o=tr_imgs_o, tr_masks_o=tr_masks_o, tr_grids_o=g_vs_tr_o,
                    tr_imgs_f=tr_imgs_f, tr_masks_f=tr_masks_f, tr_grids_f=g_vs_tr_f,
                    ca_imgs=ca_imgs, ca_masks=ca_masks, ca_grids=g_vs_ca,
                    pair_imgs_aos=pair_imgs_aos, pair_grids_aos=g_vs_pair,
                    t_r0_fapm=tf_r0, t_r0_sem=ts_r0, t_r0_probs=tp_r0, pair_r0_map=pair_r0_map, pair_indices=p_o6_idxs,
                    ckpt_path=ckpt_dir / f"{aid}_fold_O6_s{int(sd)}.pt",
                    hist_path=ckpt_dir / f"{aid}_fold_O6_s{int(sd)}.hist.json",
                    cfg_tr=cfg_tr, device=device, skip_cached=args.skip_cached,
                    tracker=None, wandb_step=wandb_step, log_to_wandb=False,
                )
                eval_vits_model.load_trainable_state_dict(st)
                p_va_s = _infer_probs_from_grids(eval_vits_model, va_imgs, g_vs_va, device, batch_size=16)
                d_va_s = extract_dets_from_prob_dict({ir_val_ids[i]: p_va_s[i] for i in range(len(ir_val_ids))}, ir_val_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
                ev_i_s = evaluate_single_frame_suite(ir_val_ids, ir_val_gt, {k: _dicts_to_preds(k, d_va_s[k]) for k in ir_val_ids}, conf_threshold=0.99, primary_iou=0.50)
                p_o6_s = _infer_probs_from_grids(eval_vits_model, aos_src_imgs[o6_idx_aos], g_vs_aos[o6_idx_aos], device, batch_size=16)
                d_o6_s = extract_dets_from_prob_dict({fk: p_o6_s[i] for i, fk in enumerate(o6_fks)}, aos_src_sz, mask_threshold=0.30, min_area=64, score_agg="p90")
                mv_o6 = _build_mv_from_src_dets(o6_vps, K_aos, d_o6_s, conf_floor=0.50, rescue_thr=0.995)
                from forestpersons.evaluation import evaluate_sar_detection_suite as _esar
                o6_cal_thr = float(aos_ev_map[aid]["per_scene"]["O6"]["cal_thr"])
                o6_gt_flat = [g for v in o6_vps for g in v["gts"]]
                o6_pr_flat = [p for v in o6_vps for p in mv_o6[str(v["vp_id"])]]
                o6_suite = _esar(o6_gt_flat, o6_pr_flat, [str(v["vp_id"]) for v in o6_vps], confidence_threshold=o6_cal_thr, fp_budgets=(0.425,))
                o6_r25 = float(o6_suite["operating_by_iou"]["iou25"]["recall"])
                o6_r50 = float(o6_suite["operating_by_iou"]["iou50"]["recall"])
                o6_ap50 = float(o6_suite["coco_standard"]["AP50"])
                vals_f1.append(float(ev_i_s["F1_50"]))
                vals_r25.append(o6_r25)
                ms_per_seed.append({"arm_id": aid, "seed": int(sd), "ir_a64_R50": ev_i_s["R50"], "ir_a64_F1_50": ev_i_s["F1_50"], "ir_a64_FP50": ev_i_s["FP50_img"], "aos_o6_cal_thr": o6_cal_thr, "aos_o6_R25": round(o6_r25, 5), "aos_o6_R50": round(o6_r50, 5), "aos_o6_AP50": round(o6_ap50, 5)})
            for met, vs in [("ir_a64_F1_50", vals_f1), ("aos_o6_R25", vals_r25)]:
                sm = summarize_multiseed_runs(vs)
                ms_summary_rows.append({"arm_id": aid, "metric": met, "n_seeds": int(sm["n"]), "mean": round(sm["mean"], 4), "sd": round(sm["sd"], 4), "cv_pct": round(sm["cv_pct"], 2), "min": round(sm["min"], 4), "max": round(sm["max"], 4)})

        # [5/9] Statistical Testing (B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni)
        print("[5/9] Computing B=5,000 paired bootstrap + exact sign-flip + Holm-Bonferroni tests...", flush=True)
        n_boot = int(cfg["statistics"]["bootstrap_resamples"])
        ir_stats = compute_image_level_holm_contrasts(
            ir_ev_map,
            [
                ("IR_vs_Arm0", "Arm3 - Arm0", "arm3_sat_feat_kd", "arm0_nodistill"),
                ("IR_vs_Arm0", "Arm4 - Arm0", "arm4_sat_ctr_kd", "arm0_nodistill"),
                ("IR_vs_Arm0", "Arm5 - Arm0", "arm5_sat_combined_kd", "arm0_nodistill"),
                ("IR_vs_Arm0", "Arm6 - Arm0", "arm6_web_feat_ctrl", "arm0_nodistill"),
                ("IR_SAT_vs_Refs", "Arm3 - Arm1", "arm3_sat_feat_kd", "arm1_feat_kd"),
                ("IR_SAT_vs_Refs", "Arm4 - Arm2", "arm4_sat_ctr_kd", "arm2_ctr_kd"),
                ("IR_SAT_vs_Refs", "Arm3 - Arm6 (Web)", "arm3_sat_feat_kd", "arm6_web_feat_ctrl"),
                ("IR_SAT_vs_Refs", "Arm3(FG) - Arm3u(Unif)", "arm3_sat_feat_kd", "arm3u_sat_feat_uniform"),
            ],
            n_resamples=n_boot, seed=seed0,
        )
        # Paired fragmentation test (Arm 3 vs Arm 3u, Arm 3 vs Arm 1)
        frag_stats: list[dict[str, Any]] = []
        for lbl, ia, ib in [("Arm3(FG) - Arm3u(Unif)", "arm3_sat_feat_kd", "arm3u_sat_feat_uniform"), ("Arm3 - Arm1", "arm3_sat_feat_kd", "arm1_feat_kd"), ("Arm3 - Arm6", "arm3_sat_feat_kd", "arm6_web_feat_ctrl")]:
            va = [ir_ev_map[ia]["per_img_frag"][k] for k in ir_val_ids]
            vb = [ir_ev_map[ib]["per_img_frag"][k] for k in ir_val_ids]
            r = paired_bootstrap_with_effect_size(va, vb, n_resamples=n_boot, seed=seed0, unit_label="image")
            frag_stats.append({"family": "IR_fragmentation", "level": "image_n600", "contrast": lbl, "sys_a": ia, "sys_b": ib, "metric": "frag_plus_dup", "n_units": r["n_units"], "val_a": round(r["val_a"], 5), "val_b": round(r["val_b"], 5), "diff": round(r["diff"], 5), "ci_low": round(r["ci_low"], 5), "ci_high": round(r["ci_high"], 5), "cohens_dz": round(r["cohens_dz"], 4), "wins_a": r["wins_a"], "ties": r["ties"], "wins_b": r["wins_b"], "p_raw": round(r["p_raw"], 6), "p_exact_signflip": ""})
        frag_stats = apply_family_holm_correction(frag_stats, family_key="family", p_key="p_raw", alpha=0.05)

        pop_stats = compute_image_level_holm_contrasts(
            pop_ev_map,
            [
                ("POP_ZS", "Arm3 - Arm0", "arm3_sat_feat_kd", "arm0_nodistill"),
                ("POP_ZS", "Arm3 - Arm1", "arm3_sat_feat_kd", "arm1_feat_kd"),
                ("POP_ZS", "Arm4 - Arm2", "arm4_sat_ctr_kd", "arm2_ctr_kd"),
                ("POP_ZS", "Arm3 - Arm6 (Web)", "arm3_sat_feat_kd", "arm6_web_feat_ctrl"),
                ("POP_ZS", "Arm5 - Arm0", "arm5_sat_combined_kd", "arm0_nodistill"),
            ],
            n_resamples=n_boot, seed=seed0,
        )
        aos_stats = compute_stage11_12a_holm_contrasts(
            aos_ev_map,
            [
                ("AOS_OOF_vs_Arm0", "Arm3 - Arm0", "arm3_sat_feat_kd", "arm0_nodistill"),
                ("AOS_OOF_vs_Arm0", "Arm4 - Arm0", "arm4_sat_ctr_kd", "arm0_nodistill"),
                ("AOS_OOF_vs_Arm0", "Arm5 - Arm0", "arm5_sat_combined_kd", "arm0_nodistill"),
                ("AOS_OOF_vs_Refs", "Arm3 - Arm1", "arm3_sat_feat_kd", "arm1_feat_kd"),
                ("AOS_OOF_vs_Refs", "Arm4 - Arm2", "arm4_sat_ctr_kd", "arm2_ctr_kd"),
                ("AOS_OOF_vs_Refs", "Arm3 - Arm6 (Web)", "arm3_sat_feat_kd", "arm6_web_feat_ctrl"),
                ("AOS_OOF_vs_Refs", "Arm3 - 16C.7", "arm3_sat_feat_kd", "vits16_16c7_ref"),
            ],
            n_resamples=n_boot, seed=seed0,
        )
        syn_stats: list[dict[str, Any]] = []
        for lbl, ia, ib in [("Arm3 - Arm0", "arm3_sat_feat_kd", "arm0_nodistill"), ("Arm4 - Arm0", "arm4_sat_ctr_kd", "arm0_nodistill"), ("Arm5 - Arm0", "arm5_sat_combined_kd", "arm0_nodistill"), ("Arm3 - Arm6", "arm3_sat_feat_kd", "arm6_web_feat_ctrl")]:
            va = [x["vis_biou"] for x in syn_per_scene_map[ia]]
            vb = [x["vis_biou"] for x in syn_per_scene_map[ib]]
            r = paired_bootstrap_with_effect_size(va, vb, n_resamples=n_boot, seed=seed0, unit_label="scene")
            syn_stats.append({"family": "Tier2_vis_BIoU", "level": f"syn_n{len(va)}", "contrast": lbl, "sys_a": ia, "sys_b": ib, "metric": "vis_biou", "n_units": r["n_units"], "val_a": round(r["val_a"], 5), "val_b": round(r["val_b"], 5), "diff": round(r["diff"], 5), "ci_low": round(r["ci_low"], 5), "ci_high": round(r["ci_high"], 5), "cohens_dz": round(r["cohens_dz"], 4), "wins_a": r["wins_a"], "ties": r["ties"], "wins_b": r["wins_b"], "p_raw": round(r["p_raw"], 6), "p_exact_signflip": ""})
        syn_stats = apply_family_holm_correction(syn_stats, family_key="family", p_key="p_raw", alpha=0.05)
        all_stats = ir_stats + frag_stats + pop_stats + aos_stats + syn_stats

        # [6/9] Export 10 CSVs
        print("[6/9] Exporting 10 CSVs, 8 PNG figures, and 121-sheet cumulative workbook...", flush=True)
        _write_csv(doc_dir / "architecture_and_projection_audit.csv", arch_rows)
        _write_csv(doc_dir / "training_and_feature_alignment.csv", align_rows)
        _write_csv(doc_dir / "ir_val600_distillation_arms.csv", ir_rows)
        _write_csv(doc_dir / "ir_body_fragmentation_and_fp_taxonomy.csv", frag_rows)
        _write_csv(doc_dir / "aos_40vp_strict_oof_loso.csv", aos_rows)
        _write_csv(doc_dir / "aos_40vp_per_scene_and_empty_clutter.csv", aos_scene_rows)
        _write_csv(doc_dir / "pop_dev200_zeroshot_transfer.csv", pop_rows)
        _write_csv(doc_dir / "tier2_synthetic_boundary_evaluation.csv", syn_rows)
        _write_csv(doc_dir / "multiseed_stability_fold_o6.csv", ms_summary_rows + ms_per_seed)
        _write_csv(doc_dir / "paired_bootstrap_holm_ci.csv", all_stats)

        # [7/9] Generate 8 PNG figures & 121-sheet cumulative workbook
        aos_gal = []
        for sc in ("O1", "O5", "O6", "F8"):
            v = next(x for x in vp_list if x["scene"] == sc)
            vid = str(v["vp_id"])
            aos_gal.append({
                "scene": sc, "img": th_frame_u8[str(v["ref_fkey"])],
                "p0": gal_probs["arm0_nodistill"][sc], "p3": gal_probs["arm3_sat_feat_kd"][sc], "p6": gal_probs["arm6_web_feat_ctrl"][sc],
                "gt": [g.box for g in v["gts"]], "b3": [d["box"] for d in aos_ev_map["arm3_sat_feat_kd"]["op_preds"][vid]],
            })
        fig_names = _generate_8_figures(
            fig_dir, ir_rows=ir_rows, frag_rows=frag_rows, aos_rows=aos_rows,
            pop_rows=pop_rows, syn_rows=syn_rows, align_rows=align_rows, ms_rows=ms_summary_rows, aos_gal=aos_gal,
        )
        wb_in = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12C.xlsx"
        wb_out = art_root / "outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12D.xlsx"
        n_sheets, wb_sha = _build_cumulative_workbook(
            wb_in, wb_out,
            [
                ("S11_12D_Arch_Bridge", arch_rows),
                ("S11_12D_Feat_Align", align_rows),
                ("S11_12D_IR_val600", ir_rows),
                ("S11_12D_IR_FragTax", frag_rows),
                ("S11_12D_AOS_40vp", aos_rows),
                ("S11_12D_AOS_PerScene", aos_scene_rows),
                ("S11_12D_POP_dev200", pop_rows),
                ("S11_12D_Syn_Boundary", syn_rows),
                ("S11_12D_MultiSeed_O6", ms_summary_rows + ms_per_seed),
                ("S11_12D_Bootstrap_Holm", all_stats),
            ],
        )
        assert _verify_preserved_workbooks(art_root, cfg["preserved_workbooks_sha256"]) == wb_shas

        # [8/9] Online W&B aggregate metrics, tables, native bar charts
        print("[8/9] Logging online W&B aggregate metrics, tables, and native charts...", flush=True)
        wb_run_id = tracker.run_id
        wb_url = tracker.run_url
        if wb_run_id is not None:
            agg = {
                "stage11_12d/best_sat_arm": best_sat_aid,
                "stage11_12d/ir_arm3_R50": ir_ev_map["arm3_sat_feat_kd"]["R50"],
                "stage11_12d/ir_arm3_FP50": ir_ev_map["arm3_sat_feat_kd"]["FP50_img"],
                "stage11_12d/ir_arm6_R50": ir_ev_map["arm6_web_feat_ctrl"]["R50"],
                "stage11_12d/aos_arm3_R25_micro": aos_ev_map["arm3_sat_feat_kd"]["LOSO_R25_micro"],
                "stage11_12d/aos_arm3_AP50": aos_ev_map["arm3_sat_feat_kd"]["AP50"],
                "stage11_12d/aos_arm3_FP25": aos_ev_map["arm3_sat_feat_kd"]["LOSO_FP25"],
                "stage11_12d/aos_arm6_R25_micro": aos_ev_map["arm6_web_feat_ctrl"]["LOSO_R25_micro"],
                "stage11_12d/n_stat_tests": len(all_stats),
                "stage11_12d/n_holm_sig_05": sum(1 for r in all_stats if r.get("sig_holm_05")),
                "stage11_12d/workbook_sheets": n_sheets,
                "stage11_12d/elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
            tracker.log(agg)
            tracker.update_summary(agg)
            tracker.log_table("stage11_12d_ir_val600", columns=list(ir_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in ir_rows[0].keys()] for r in ir_rows])
            tracker.log_table("stage11_12d_aos_40vp", columns=list(aos_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in aos_rows[0].keys()] for r in aos_rows])
            tracker.log_table("stage11_12d_syn_boundary", columns=list(syn_rows[0].keys()), rows=[[None if r[k] == "" else r[k] for k in syn_rows[0].keys()] for r in syn_rows])
            tracker.log_table("stage11_12d_paired_bootstrap_holm", columns=list(all_stats[0].keys()), rows=[[None if r[k] == "" else r[k] for k in all_stats[0].keys()] for r in all_stats])
            try:
                if tracker._wandb is not None and tracker._run is not None:
                    t_ir = tracker._wandb.Table(columns=["Arm", "R50", "F1_50"], data=[[r["short_label"], r["R50"], r["F1_50"]] for r in ir_rows])
                    t_ao = tracker._wandb.Table(columns=["Arm", "R25_micro", "AP50"], data=[[r["short_label"], r["LOSO_R25_micro"], r["AP50"]] for r in aos_rows])
                    tracker._run.log({
                        "stage11_12d/bar_IR_F1": tracker._wandb.plot.bar(t_ir, "Arm", "F1_50", title="Stage 11.12D: IR val600 F1@50"),
                        "stage11_12d/bar_AOS_R25_micro": tracker._wandb.plot.bar(t_ao, "Arm", "R25_micro", title="Stage 11.12D: AOS OOF R25 (micro)"),
                    })
            except Exception as exc:
                print(f"  [warn] Native W&B chart skipped: {exc}", flush=True)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.12D", "experiment_id": cfg["experiment_id"], "status": "completed_awaiting_approval",
            "device": str(device), "elapsed_seconds": elapsed, "rss_mib": _rss_mib(),
            "frozen_winner": cfg["frozen_winner"], "frozen_winner_changed": False,
            "protected_test_accessed": False, "airesq_zip_reopened": False,
            "best_sat_arm_for_multiseed": best_sat_aid,
            "helper_parity_max_abs_diff": parity_diff,
            "checkpoints_sha256": {"vits16_16c7": vits_sha, "vitl16_sat_11_2": sat_sha, "vitl16_web_11_3": web_sha},
            "workbook_out_name": wb_out.name, "workbook_out_sheets": n_sheets, "workbook_out_sha256": wb_sha,
            "preserved_workbooks_sha256": wb_shas,
            "bibliography_counts": {"internship": bib_ir, "publication": bib_pub},
            "figures": fig_names,
            "wandb": {"run_id": wb_run_id, "url": wb_url, "project": cfg["runtime"]["wandb_project"], "group": cfg["runtime"]["wandb_group"]},
            "n_stat_tests": len(all_stats),
            "n_holm_sig_05": sum(1 for r in all_stats if r.get("sig_holm_05")),
            "next_stages_started": False,
        }
        (doc_dir / "stage_11_12d_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Stage 11.12D complete in {elapsed:.1f}s | workbook={wb_out.name} ({n_sheets} sheets) | W&B={wb_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
