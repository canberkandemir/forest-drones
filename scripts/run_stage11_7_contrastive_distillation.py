#!/usr/bin/env python3
"""Stage 11.7: Contrastive Distillation Loss (Thermal Teacher -> AOS Student).

Strict 6-fold scene-disjoint LOSO comparison extending Stage 11.6:
  - Reused Stage 11.6 controls (SHA-256 verified, NOT retrained):
      * arm0_nodistill (all): L_seg only
      * arm1_feat_kd (O1..O6): L_seg + 0.5 * L_feat (cos + std-L2)
      * arm1b_feat_prob_kd (O1..O6): Arm 1 + 0.25 * soft-prob BCE
  - New contrastive arms (6 strict LOSO folds, 250 unlabeled pairs/fold):
      * arm2_contrastive_kd: L_seg + 0.10 * L_ctr (tau=0.10, fn_cos=0.85, r=1)
      * arm2b_feat_contrastive_kd: L_seg + 0.50 * L_feat + 0.10 * L_ctr
  - Post-hoc diagnostic sensitivity ablations (fold O6 ONLY, not used to retune):
      * diag_tau007 (tau=0.07), diag_tau020 (tau=0.20), diag_noguard (fn=1.01, r=0)

Protected splits (ForestPersonsIR test1376, AOS F0-F7/F9/F11) remain strictly locked.
Empty scenes (F8, F10) never enter distillation training.
All 6 prior workbooks (116-sheet, Stage 11.2-11.6) remain byte-identically unchanged.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device

PRESERVED_WB_116_SHA256 = "0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b"
PRESERVED_WB_112_SHA256 = "8d1543c83a0ed57b9d3ecc851d80974bb4aa51d32d17bca9eb2cd5554d1d8991"
PRESERVED_WB_113_SHA256 = "e1de0e686121360f379138b76e6d2f200afb0b1cd56bbe84ebb5e631d697bc16"
PRESERVED_WB_114_SHA256 = "a23421c9b9ec400562a69e97158288938855b50695cfa1f8d4b9334bb3479a9c"
PRESERVED_WB_115_SHA256 = "2bc6cadcb4d3166006d58b6d176846eb2b9ab1b55c04f2288c01f5ce3d7f5e81"
PRESERVED_WB_116P_SHA256 = "e161d9c8ddb6acdac56911e70ec967ff9bb55b809bb1261dac2407b0d83a9b24"

EXPECTED_VITS_WEB_SHA256 = "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"
EXPECTED_TEACHER_CKPT_SHA256 = "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161"

MAIN_ARMS: tuple[str, ...] = (
    "arm0_nodistill",
    "arm1_feat_kd",
    "arm1b_feat_prob_kd",
    "arm2_contrastive_kd",
    "arm2b_feat_contrastive_kd",
)

ARM_DISPLAY: dict[str, str] = {
    "arm0_nodistill": "Arm 0: No-Distill Control",
    "arm1_feat_kd": "Arm 1: Feat KD (cos+L2)",
    "arm1b_feat_prob_kd": "Arm 1b: Feat+Prob KD",
    "arm2_contrastive_kd": "Arm 2: Contrastive KD (τ=0.10)",
    "arm2b_feat_contrastive_kd": "Arm 2b: Feat+Contrastive KD",
}


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_7_contrastive_distillation.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--workbook-in", type=Path, default=None)
    p.add_argument("--workbook-out", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--skip-cached", action="store_true")
    p.add_argument("--local-files-only", action="store_true", default=True)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    add_wandb_arguments(p)
    return p.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _train_contrastive_student_fold(
    shared_backbone: Any,
    spec: Any,
    *,
    arm_id: str,
    fold_tag: str,
    lambda_feat: float,
    lambda_ctr: float,
    temperature: float,
    fn_cos_threshold: float,
    neighbor_radius: int,
    anchors_per_scale: tuple[int, ...],
    salience_thr: float,
    tr_imgs_o: np.ndarray,
    tr_masks_o: np.ndarray,
    tr_imgs_f: np.ndarray,
    tr_masks_f: np.ndarray,
    mm_ir_o: np.memmap,
    mm_ir_f: np.memmap,
    ca_imgs: np.ndarray,
    ca_masks: np.ndarray,
    mm_ir_c: np.memmap,
    pair_imgs_aos: np.ndarray,
    pair_grids_aos: np.ndarray,
    pair_teacher_feats: list[np.ndarray],
    pair_teacher_probs: np.ndarray,
    pair_indices: list[int],
    device: Any,
    epochs: int,
    batch_size: int,
    distill_bs: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    tracker: ExperimentTracker | None = None,
    wandb_step_counter: list[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    import torch
    from forestpersons.segmentation import BinarySegmentationLoss
    from forestpersons.segmentation.contrastive_distillation import SpatialContrastiveDistillationLoss
    from scripts import run_stage11_6_self_distillation as _s11_6

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _s11_6._build_fresh_vits_student(shared_backbone, spec).to(device)
    seg_crit = BinarySegmentationLoss()
    kd_crit = SpatialContrastiveDistillationLoss(
        lambda_ctr=lambda_ctr,
        lambda_feat=lambda_feat,
        temperature=temperature,
        fn_cos_threshold=fn_cos_threshold,
        neighbor_radius=neighbor_radius,
        anchors_per_scale=anchors_per_scale,
        salience_thr=salience_thr,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    rng = np.random.default_rng(seed)
    n_tr = len(tr_imgs_o)
    n_pairs = len(pair_indices)
    hist: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = rng.permutation(n_tr)
        flips = rng.random(n_tr) < 0.5
        seg_sum, ctr_sum, feat_sum, cos_sum, l2_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        psim_sum, nsim_sum, vneg_sum, steps = 0.0, 0.0, 0.0, 0

        for i0 in range(0, n_tr, batch_size):
            idxs = order[i0 : i0 + batch_size]
            fl = flips[i0 : i0 + batch_size]
            xb_np = np.empty((len(idxs), 3, 256, 320), dtype=np.float32)
            yb_np = np.empty((len(idxs), 1, 256, 320), dtype=np.float32)
            gb_np = np.empty((len(idxs), 4, 384, 16, 20), dtype=np.float32)
            for j, (idx, is_f) in enumerate(zip(idxs, fl)):
                xb_np[j] = tr_imgs_f[idx] if is_f else tr_imgs_o[idx]
                yb_np[j] = tr_masks_f[idx] if is_f else tr_masks_o[idx]
                gb_np[j] = mm_ir_f[idx] if is_f else mm_ir_o[idx]
            xb = torch.from_numpy(xb_np).to(device=device, dtype=torch.float32)
            yb = torch.from_numpy(yb_np).to(device=device, dtype=torch.float32)
            gb = torch.from_numpy(gb_np).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            ir_logits = model.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
            sd = seg_crit(ir_logits, yb)
            seg_loss = sd["loss"] if isinstance(sd, dict) else sd

            p_sel = [pair_indices[int(k)] for k in rng.integers(0, n_pairs, size=distill_bs)]
            xa = torch.from_numpy(pair_imgs_aos[p_sel]).to(device=device, dtype=torch.float32)
            ga = torch.from_numpy(pair_grids_aos[p_sel]).to(device=device, dtype=torch.float32)
            tf_list = [torch.from_numpy(tf[p_sel]).to(device=device, dtype=torch.float32) for tf in pair_teacher_feats]
            tp_b = torch.from_numpy(pair_teacher_probs[p_sel]).to(device=device, dtype=torch.float32)

            sf_list = model.encode_from_semantic_grids(xa, [ga[:, li] for li in range(4)])
            kd = kd_crit(sf_list, tf_list, teacher_probs=tp_b, rng=rng)
            total_loss = seg_loss + kd["loss"]

            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite loss in {arm_id} fold={fold_tag} ep={ep} step={steps}: {total_loss}")

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()

            seg_sum += float(seg_loss.detach().cpu().item())
            ctr_sum += float(kd["ctr_loss"].detach().cpu().item())
            feat_sum += float(kd["feat_loss"].detach().cpu().item())
            cos_sum += float(kd["cos_loss"].detach().cpu().item())
            l2_sum += float(kd["l2_loss"].detach().cpu().item())
            psim_sum += float(kd["pos_sim_mean"])
            nsim_sum += float(kd["neg_sim_mean"])
            vneg_sum += float(kd["valid_neg_frac"])
            steps += 1

        # IR calibration pseudo-mask Dice monitoring
        model.eval()
        c_inter, c_pred, c_tgt = 0.0, 0.0, 0.0
        with torch.inference_mode():
            for i0 in range(0, len(ca_imgs), 16):
                xb = torch.from_numpy(ca_imgs[i0 : i0 + 16]).to(device=device, dtype=torch.float32)
                yb = torch.from_numpy(ca_masks[i0 : i0 + 16]).to(device=device, dtype=torch.float32)
                gb = torch.from_numpy(np.array(mm_ir_c[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
                pr = (torch.sigmoid(model.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])) >= 0.5).float()
                c_inter += float((pr * yb).sum().cpu().item())
                c_pred += float(pr.sum().cpu().item())
                c_tgt += float(yb.sum().cpu().item())
        dice = (2.0 * c_inter + 1e-6) / (c_pred + c_tgt + 1e-6)
        row = {
            "arm_id": arm_id, "fold": fold_tag, "epoch": ep,
            "seg_loss": round(seg_sum / max(1, steps), 5),
            "ctr_loss": round(ctr_sum / max(1, steps), 5),
            "feat_loss": round(feat_sum / max(1, steps), 5),
            "cos_loss": round(cos_sum / max(1, steps), 5),
            "l2_loss": round(l2_sum / max(1, steps), 5),
            "pos_sim_mean": round(psim_sum / max(1, steps), 5),
            "neg_sim_mean": round(nsim_sum / max(1, steps), 5),
            "valid_neg_frac": round(vneg_sum / max(1, steps), 5),
            "cal_pseudo_dice": round(dice, 5),
            "temperature": temperature,
            "fn_cos_threshold": fn_cos_threshold,
            "neighbor_radius": neighbor_radius,
            "epoch_seconds": round(time.perf_counter() - t_ep, 2),
        }
        hist.append(row)
        # Monotonic global step to avoid W&B step-reset warnings
        if tracker is not None and fold_tag == "O6" and wandb_step_counter is not None:
            wandb_step_counter[0] += 1
            tracker.log({
                f"train/{arm_id}_{fold_tag}/epoch": ep,
                f"train/{arm_id}_{fold_tag}/seg_loss": row["seg_loss"],
                f"train/{arm_id}_{fold_tag}/ctr_loss": row["ctr_loss"],
                f"train/{arm_id}_{fold_tag}/feat_loss": row["feat_loss"],
                f"train/{arm_id}_{fold_tag}/pos_sim": row["pos_sim_mean"],
                f"train/{arm_id}_{fold_tag}/neg_sim": row["neg_sim_mean"],
                f"train/{arm_id}_{fold_tag}/valid_neg_frac": row["valid_neg_frac"],
                f"train/{arm_id}_{fold_tag}/cal_dice": row["cal_pseudo_dice"],
            }, step=wandb_step_counter[0])

    dt = time.perf_counter() - t0
    state_cpu = {k: v.detach().cpu().clone() for k, v in model.trainable_state_dict().items()}
    print(
        f"    [train] {arm_id:24s} fold={fold_tag:3s} | {epochs} ep in {dt:.1f}s "
        f"| seg={hist[-1]['seg_loss']:.4f} ctr={hist[-1]['ctr_loss']:.4f} feat={hist[-1]['feat_loss']:.4f} "
        f"psim={hist[-1]['pos_sim_mean']:.3f} nsim={hist[-1]['neg_sim_mean']:.3f} vneg={hist[-1]['valid_neg_frac']:.3f} "
        f"dice={hist[-1]['cal_pseudo_dice']:.4f}",
        flush=True,
    )
    return state_cpu, hist, dt


def _generate_figures(
    fig_dir: Path,
    train_hist: list[dict[str, Any]],
    s116_hist: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    ir_rows: list[dict[str, Any]],
    froc_data: dict[str, Any],
    aos_summary: list[dict[str, Any]],
    aos_oof_families: list[dict[str, Any]],
    aos_scene_rows: list[dict[str, Any]],
    veg_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    heatmaps: list[dict[str, Any]],
    gallery: list[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    cols = {
        "arm0_nodistill": "#475569",
        "arm1_feat_kd": "#0D9488",
        "arm1b_feat_prob_kd": "#2563EB",
        "arm2_contrastive_kd": "#D97706",
        "arm2b_feat_contrastive_kd": "#7C3AED",
    }
    short_lbl = {
        "arm0_nodistill": "Arm 0 (No KD)",
        "arm1_feat_kd": "Arm 1 (Feat)",
        "arm1b_feat_prob_kd": "Arm 1b (F+P)",
        "arm2_contrastive_kd": "Arm 2 (Ctr)",
        "arm2b_feat_contrastive_kd": "Arm 2b (F+Ctr)",
    }

    # Fig 1: Architecture & Collision-Guarded InfoNCE Diagram
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=160)
    ax.set_xlim(0, 13.0); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.set_title("Stage 11.7: Collision-Guarded Spatial InfoNCE Distillation (Thermal Teacher → AOS Student)", fontsize=11, fontweight="bold", pad=8)

    def _bx(x, y, w, h, txt, fc, ec="#1E293B", fs=7.6):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color="#0F172A")

    def _ar(x1, y1, x2, y2, c="#334155", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color=c, ls=ls))

    _bx(0.25, 3.35, 2.0, 1.15, "Single-View LWIR\nR0_single_view\n(0.0 px aligned)", "#F1F5F9")
    _bx(2.65, 3.3, 2.6, 1.25, "Frozen Teacher T\nViT-S/16 + 16C.7 ckpt\n(24.5M frozen · detached)", "#E2E8F0", "#475569")
    _bx(5.65, 3.35, 2.35, 1.15, "Salience-Balanced\nAnchors (p_T ≥ 0.15)\nA=(128,128,128,80)", "#FEF3C7", "#D97706")
    _bx(0.25, 1.35, 2.0, 1.15, "AOS Integral Views\n10 MR-18C Modes\n(O\\{s}, 250 pairs/fold)", "#CCFBF1", "#0D9488")
    _bx(2.65, 1.3, 2.6, 1.25, "Student S (Unchanged)\nFrozen ViT-S/16 + Fresh\nDinoUNet (2.92M train)", "#DBEAFE", "#2563EB")
    _bx(5.65, 1.35, 2.35, 1.15, "Collision-Guarded\nSpatial InfoNCE\nτ=0.10 · λ_ctr=0.10", "#F3E8FF", "#7C3AED")
    _bx(8.45, 1.65, 4.25, 2.8, "Negative Mask & 5-Arm Controls\n\nExclude from denominator N(i):\n  1. Self j = i (positive target)\n  2. Same-image neighbor |Δx|,|Δy| ≤ 1\n  3. Teacher FN collision cos(t_i,t_j) > 0.85\n  (Safety fallback: cross-image if |N|=0)\n\nReused S11.6: Arm 0, Arm 1, Arm 1b\nNew S11.7: Arm 2 (Ctr), Arm 2b (F+Ctr)\nExploratory O6: τ∈{0.07,0.20}, No-Guard", "#FFF7ED", "#EA580C", fs=7.3)
    _ar(2.28, 3.92, 2.62, 3.92); _ar(5.28, 3.92, 5.62, 3.92)
    _ar(2.28, 1.92, 2.62, 1.92); _ar(5.28, 1.92, 5.62, 1.92)
    _ar(6.82, 3.32, 6.82, 2.53, c="#DC2626", ls="--")
    _ar(8.03, 1.92, 8.42, 2.4, c="#7C3AED", ls="-")
    ax.text(6.5, 0.45, "Inference architecture identical to Stage 11.6 (2,924,281 trainable params). Zero GT AOS labels used. Stage 11.8 silhouette GT not started.", ha="center", fontsize=7.5, color="#475569")
    fig.tight_layout()
    fn = "01_contrastive_kd_architecture_and_fn_guard.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 2: Training curves (O6) + InfoNCE pos/neg sims + 5-arm OOF alignment
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), dpi=160)
    for aid in ("arm0_nodistill", "arm1_feat_kd", "arm1b_feat_prob_kd"):
        ft = "all" if aid == "arm0_nodistill" else "O6"
        sub = sorted([r for r in s116_hist if r["arm_id"] == aid and r["fold"] == ft], key=lambda z: int(z["epoch"]))
        axes[0].plot([int(r["epoch"]) for r in sub], [float(r["seg_loss"]) for r in sub], ls="--", lw=1.5, color=cols[aid], label=short_lbl[aid])
    for aid in ("arm2_contrastive_kd", "arm2b_feat_contrastive_kd"):
        sub = sorted([r for r in train_hist if r["arm_id"] == aid and r["fold"] == "O6"], key=lambda z: int(z["epoch"]))
        ep = [int(r["epoch"]) for r in sub]
        axes[0].plot(ep, [float(r["seg_loss"]) for r in sub], marker="o", ms=3.5, lw=1.9, color=cols[aid], label=short_lbl[aid])
        axes[1].plot(ep, [float(r["pos_sim_mean"]) for r in sub], marker="o", ms=3.5, lw=1.8, color=cols[aid], label=f"{short_lbl[aid]} pos")
        axes[1].plot(ep, [float(r["neg_sim_mean"]) for r in sub], ls=":", lw=1.6, color=cols[aid], label=f"{short_lbl[aid]} neg")
    axes[0].set_title("IR Supervised Seg Loss (fold O6, 10 ep)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Seg Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=6.5)
    axes[1].set_title("InfoNCE Pos vs. Guarded-Neg Cosine Sim (O6)"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Cosine Sim"); axes[1].set_ylim(-0.1, 1.05); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=6.2)

    scales = ["F4", "F8", "F16", "F32"]; xs = np.arange(4); bw = 0.16
    for idx, aid in enumerate(MAIN_ARMS):
        vals = [next(r["cos_sim_mean"] for r in align_rows if r["arm_id"] == aid and r["scale"] == s) for s in scales]
        axes[2].bar(xs + (idx - 2) * bw, vals, bw, color=cols[aid], label=short_lbl[aid])
    axes[2].set_xticks(xs); axes[2].set_xticklabels(scales); axes[2].set_ylim(0, 1.06)
    axes[2].set_ylabel("Mean Cosine Sim (OOF AOS vs Teacher Th)"); axes[2].set_title("OOF Feature Alignment (5 Arms)"); axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=5.8, loc="lower right")
    fig.tight_layout()
    fn = "02_training_and_feature_alignment_5arm.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 3: IR val600 matched a64 bars + FROC25/FROC50
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), dpi=160)
    mks = ["AP", "AP25", "AP50", "AP75", "R50", "F1_50", "FP50_img"]; xm = np.arange(len(mks)); bw = 0.16
    for idx, aid in enumerate(MAIN_ARMS):
        rr = next(r for r in ir_rows if r["arm_id"] == aid and r["regime"] == "matched_area64_p90_thr99")
        axes[0].bar(xm + (idx - 2) * bw, [rr[k] for k in mks], bw, color=cols[aid], label=short_lbl[aid])
    axes[0].set_xticks(xm); axes[0].set_xticklabels(["AP", "AP25", "AP50", "AP75", "R50", "F1@50", "FP50"], fontsize=7.5); axes[0].set_ylim(0, 1.12)
    axes[0].set_title("IR val600 (matched area=64, p90, thr=0.99)"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=5.9)
    for ax_i, (ik, ttl) in enumerate([("iou_0.25", "IR FROC @ IoU 0.25"), ("iou_0.50", "IR FROC @ IoU 0.50")]):
        for aid in MAIN_ARMS:
            c = froc_data[aid][ik]["curve"]
            axes[ax_i + 1].plot([p["fp_per_image"] for p in c], [p["recall"] for p in c], lw=1.7, color=cols[aid], label=short_lbl[aid])
        axes[ax_i + 1].axvline(0.425, color="#DC2626", ls="--", lw=1.0)
        axes[ax_i + 1].set_xlim(0, 1.0); axes[ax_i + 1].set_ylim(0.6, 1.01)
        axes[ax_i + 1].set_xlabel("FP / image"); axes[ax_i + 1].set_ylabel("Recall"); axes[ax_i + 1].set_title(ttl); axes[ax_i + 1].grid(alpha=0.3)
    fig.tight_layout()
    fn = "03_ir_val600_matched_a64_and_froc.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 4: AOS OOF families (5 arms) + MR-25 vs preserved references
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), dpi=160)
    fams = ["Single_A", "Integral_C2_N96", "Canonical_F_N16_R55"]; xf = np.arange(3); bw = 0.16
    for idx, aid in enumerate(MAIN_ARMS):
        vals = [next(r["OOF_R25"] for r in aos_oof_families if r["arm_id"] == aid and r["family"] == fm and r["regime"] == "strict_oof_loso") for fm in fams]
        axes[0].bar(xf + (idx - 2) * bw, vals, bw, color=cols[aid], label=short_lbl[aid])
    axes[0].set_xticks(xf); axes[0].set_xticklabels(["Single-View\n(A)", "Integral N96\n(C2)", "Canonical MR-25\n(N16, R5.5)"], fontsize=8); axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Strict OOF LOSO R25 (≤0.425 cal)"); axes[0].set_title("AOS Out-of-Fold Recall by Representation (5 Arms)"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=6.3)

    sub_s = [r for r in aos_summary if r["regime"] in ("strict_oof_loso", "preserved_baseline")]
    lbls_s = [r["display_label"] for r in sub_s][::-1]
    ys = np.arange(len(lbls_s))
    c_s = [cols.get(r["model_key"], "#94A3B8") for r in sub_s][::-1]
    vals_fr = [r["FROC25_0425"] for r in sub_s][::-1]
    axes[1].barh(ys, vals_fr, color=c_s, height=0.66)
    for y0, v0 in zip(ys, vals_fr):
        axes[1].text(v0 + 0.012, y0, f"{v0:.3f}", va="center", fontsize=6.9)
    axes[1].set_yticks(ys); axes[1].set_yticklabels(lbls_s, fontsize=7.2); axes[1].set_xlim(0, 1.15)
    axes[1].set_title("MR-25 FROC25@0.425 (OOF pos30 vs Preserved 40-vp Refs)"); axes[1].grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fn = "04_aos_oof_families_and_vs_baselines.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 5: Per-scene O1-O6 OOF R25/FP25 + unseen empty forest clutter
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), dpi=160)
    scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]; xsc = np.arange(6); bw = 0.16
    for ax_i, (met, ttl) in enumerate([("oof_R25", "OOF Per-Scene Recall25 (MR-25)"), ("oof_FP25_img", "OOF Per-Scene FP25/img (MR-25)")]):
        for idx, aid in enumerate(MAIN_ARMS):
            vs = [next(r[met] for r in aos_scene_rows if r["arm_id"] == aid and r["scene"] == s) for s in scenes]
            axes[ax_i].bar(xsc + (idx - 2) * bw, vs, bw, color=cols[aid], label=short_lbl[aid])
        axes[ax_i].set_xticks(xsc); axes[ax_i].set_xticklabels(scenes); axes[ax_i].set_title(ttl); axes[ax_i].grid(axis="y", alpha=0.3)
        if ax_i == 0:
            axes[ax_i].set_ylim(0, 1.12); axes[ax_i].legend(fontsize=5.8, loc="lower left")
        else:
            axes[ax_i].axhline(0.425, color="#DC2626", ls="--", lw=1.0)
    xe = np.arange(2)
    for idx, aid in enumerate(MAIN_ARMS):
        vs = [next(r["comp_ge64_per_img_030"] for r in veg_rows if r["arm_id"] == aid and r["scene"] == s) for s in ("F8", "F10")]
        axes[2].bar(xe + (idx - 2) * bw, vs, bw, color=cols[aid], label=short_lbl[aid])
    axes[2].set_xticks(xe); axes[2].set_xticklabels(["F8 (unseen empty)", "F10 (unseen empty)"])
    axes[2].set_ylabel("Raw Comps (≥0.30, area≥64)/img"); axes[2].set_title("Unseen Empty-Forest Clutter"); axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fn = "05_aos_per_scene_loso_and_empty_clutter.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 6: Exploratory fold-O6 temperature & FN-guard sensitivity ablation
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=160)
    ab_lbls = [r["label"] for r in ablation_rows]
    xa = np.arange(len(ab_lbls))
    ab_cols = ["#94A3B8", "#D97706", "#0284C7", "#DC2626"]
    for ax_i, (k, ttl, ylim) in enumerate([
        ("ir_a64_R50", "IR val600 a64 R50 (O6 fold)", (0.85, 1.0)),
        ("oof_F8_cos", "OOF F8 Cosine Sim vs Teacher (O6)", (0.35, 0.70)),
        ("empty_clutter_mean", "Mean F8/F10 Raw Clutter Comps/img", (0.0, 12.0)),
    ]):
        vs = [r[k] for r in ablation_rows]
        axes[ax_i].bar(xa, vs, color=ab_cols[: len(vs)], width=0.58)
        for x0, v0 in zip(xa, vs):
            axes[ax_i].text(x0, v0 + (ylim[1] - ylim[0]) * 0.02, f"{v0:.3f}" if k != "empty_clutter_mean" else f"{v0:.1f}", ha="center", fontsize=7.5)
        axes[ax_i].set_xticks(xa); axes[ax_i].set_xticklabels(ab_lbls, fontsize=7.4, rotation=10)
        axes[ax_i].set_ylim(*ylim); axes[ax_i].set_title(ttl, fontsize=9); axes[ax_i].grid(axis="y", alpha=0.3)
    fig.suptitle("Stage 11.7 Exploratory Sensitivity Ablation (Fold O6 Only — Not Used for Primary Selection)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fn = "06_contrastive_temp_and_fn_guard_ablation.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 7: Spatial feature alignment heatmaps (O2 & O6, scale F8, Arm 0 / Arm 1 / Arm 2 / Arm 2b)
    fig, axes = plt.subplots(len(heatmaps), 5, figsize=(15.0, 2.9 * len(heatmaps)), dpi=150)
    if len(heatmaps) == 1:
        axes = np.expand_dims(axes, axis=0)
    for ri, hm in enumerate(heatmaps):
        axes[ri, 0].imshow(hm["img"], cmap="gray", vmin=0, vmax=255)
        for bx in hm["gt_boxes"]:
            axes[ri, 0].add_patch(mpatches.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="#22C55E", lw=1.1))
        axes[ri, 0].set_ylabel(hm["title"], fontsize=8, fontweight="bold")
        for ci, (k, ttl) in enumerate([("cos_a0", "Arm 0 (No KD)"), ("cos_a1", "Arm 1 (Feat)"), ("cos_a2", "Arm 2 (Ctr)"), ("cos_a2b", "Arm 2b (F+Ctr)")], 1):
            im = axes[ri, ci].imshow(hm[k], cmap="viridis", vmin=0.0, vmax=1.0)
            if ri == 0:
                axes[ri, ci].set_title(f"{ttl} F8 Cos", fontsize=8.3, fontweight="bold")
            fig.colorbar(im, ax=axes[ri, ci], fraction=0.045, pad=0.02)
        if ri == 0:
            axes[ri, 0].set_title("AOS Integral + GT", fontsize=8.3, fontweight="bold")
        for ci in range(5):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
    fig.suptitle("Stage 11.7: Out-of-Fold Spatial Feature Alignment (F8) vs. Frozen Single-View Teacher", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    fn = "07_feature_alignment_heatmaps_5arm.png"; fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 8: Probability map gallery (O2, O6, empty F8)
    fig, axes = plt.subplots(len(gallery), 6, figsize=(16.5, 2.75 * len(gallery)), dpi=150)
    if len(gallery) == 1:
        axes = np.expand_dims(axes, axis=0)
    titles = ["Input + GT", "Teacher (R0)", "Arm 1 (Feat)", "Arm 2 (Ctr)", "Arm 2b (F+Ctr)", "Arm 2b − Arm 1"]
    for ri, g_it in enumerate(gallery):
        axes[ri, 0].imshow(g_it["img"], cmap="gray", vmin=0, vmax=255)
        for bx in g_it["gt_boxes"]:
            axes[ri, 0].add_patch(mpatches.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="#22C55E", lw=1.1))
        axes[ri, 0].set_ylabel(g_it["title"], fontsize=8, fontweight="bold")
        axes[ri, 1].imshow(g_it["p_teacher"], cmap="inferno", vmin=0, vmax=1)
        axes[ri, 2].imshow(g_it["p_arm1_feat_kd"], cmap="inferno", vmin=0, vmax=1)
        axes[ri, 3].imshow(g_it["p_arm2_contrastive_kd"], cmap="inferno", vmin=0, vmax=1)
        axes[ri, 4].imshow(g_it["p_arm2b_feat_contrastive_kd"], cmap="inferno", vmin=0, vmax=1)
        axes[ri, 5].imshow(g_it["p_arm2b_feat_contrastive_kd"] - g_it["p_arm1_feat_kd"], cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        for ci in range(6):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(titles[ci], fontsize=8.2, fontweight="bold")
    fig.suptitle("Stage 11.7: Out-of-Fold AOS Integral Probability Maps & Contrastive Delta", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    fn = "08_probmap_gallery_and_failure_cases.png"; fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    return saved


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as F

    from forestpersons import aos_pose_correction as _apc
    from forestpersons import aos_visibility as _av
    from forestpersons.evaluation import (
        EvaluationPrediction as _EP,
        evaluate_custom_metrics as _ecustom,
        evaluate_sar_detection_suite as _esar,
    )
    from forestpersons.mr25_multiview_fusion import (
        fuse_projected_detections as _fpd,
        project_multiview_detections as _pmd,
    )
    from forestpersons.segmentation import BinarySegmentationLoss as _BSL, DinoUNetInspired as _DUI
    from forestpersons.segmentation.contrastive_distillation import (
        CANONICAL_AOS_DISTILL_MODES as _MODES,
        EMPTY_AOS_SCENES as _EMP,
        POSITIVE_AOS_SCENES as _POS,
        compute_feature_alignment_metrics as _cfam,
        verify_fold_disjointness as _vfd,
    )
    from forestpersons.segmentation.proposals import _components as _comps
    from forestpersons.segmentation.stage11_3_analysis import (
        paired_f1_bootstrap_ci as _pfb,
        paired_ratio_bootstrap_ci as _prb,
    )
    from forestpersons.segmentation.vitl_dino_unet import (
        build_dino_unet_from_spec as _bdu,
        get_backbone_spec as _gbs,
        verify_hf_backbone_cache as _vhbc,
    )
    from scripts import run_stage11_2_vitl_sat493m_dino_unet as _s11_2
    from scripts import run_stage11_3_vitl_web_comparison as _s11_3
    from scripts import run_stage11_6_self_distillation as _s11_6
    from scripts.run_mr18b_aos_visibility_optimization import parse_yolo_txt_to_gts as _pyolo
    from scripts.run_mr18c_aos_pose_correction import NON_TEST_SCENES as _NTS, load_mr18b_focal_plane_params as _lmfp
    from scripts.run_mr25_geometric_multiview_detection import (
        BASELINE_ARMS as _BARMS,
        evaluate_prediction_set as _eps,
        nested_subset_views as _nsv,
        select_best_arm_and_thr_on_cal as _sbat,
    )
    from scripts.run_phase16c6_dino_unet_thermal import ThermalMaskDataset as _TMD
    from scripts.run_phase16c7_dino_unet_calibration import (
        CALIBRATION_FP_BUDGETS as _CFB,
        MASK_THRESHOLDS as _P7MT,
        MIN_AREAS as _P7MA,
        SCORE_AGGREGATIONS as _P7SA,
        SCORE_THRESHOLDS as _P7ST,
        extract_component_records as _ecr,
        load_eval_gt_with_sequences as _leg,
        records_to_predictions as _rtp,
        run_calibration_grid_search as _rcgs,
    )

    _s11_2.__dict__.update({
        "av": _av, "apc": _apc, "parse_yolo_txt_to_gts": _pyolo,
        "NON_TEST_SCENES": _NTS, "load_mr18b_focal_plane_params": _lmfp,
        "BASELINE_ARMS": _BARMS, "nested_subset_views": _nsv,
        "extract_component_records": _ecr, "EvaluationPrediction": _EP,
    })
    _s11_3.__dict__.update({
        "BASELINE_ARMS": _BARMS, "EvaluationPrediction": _EP,
        "NON_TEST_SCENES": _NTS, "evaluate_prediction_set": _eps,
        "evaluate_sar_detection_suite": _esar,
        "fuse_projected_detections": _fpd,
        "project_multiview_detections": _pmd,
        "select_best_arm_and_thr_on_cal": _sbat,
    })
    _s11_6.__dict__.update({
        "BinarySegmentationLoss": _BSL, "DinoUNetInspired": _DUI,
        "ThermalMaskDataset": _TMD, "extract_component_records": _ecr,
        "records_to_predictions": _rtp, "evaluate_custom_metrics": _ecustom,
        "evaluate_sar_detection_suite": _esar,
    })

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    out_dir = args.output_dir or (out_root / "stage11_7_contrastive_distillation")
    args.workbook_in = args.workbook_in or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_6.xlsx")
    args.workbook_out = args.workbook_out or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_7.xlsx")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_7"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)

    # Verify all 6 preserved workbooks byte-identically
    wb116 = out_root / "final_selection/LogXY_Benchmark_20261213_selection.xlsx"
    wb112 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx"
    wb113 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx"
    wb114 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_4.xlsx"
    wb115 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_5.xlsx"
    wb116p = args.workbook_in
    wb_digests = {
        "116-sheet": (_sha256(wb116) if wb116.is_file() else None, PRESERVED_WB_116_SHA256),
        "Stage 11.2": (_sha256(wb112) if wb112.is_file() else None, PRESERVED_WB_112_SHA256),
        "Stage 11.3": (_sha256(wb113) if wb113.is_file() else None, PRESERVED_WB_113_SHA256),
        "Stage 11.4": (_sha256(wb114) if wb114.is_file() else None, PRESERVED_WB_114_SHA256),
        "Stage 11.5": (_sha256(wb115) if wb115.is_file() else None, PRESERVED_WB_115_SHA256),
        "Stage 11.6": (_sha256(wb116p), PRESERVED_WB_116P_SHA256),
    }
    for lbl, (got, want) in wb_digests.items():
        if got is not None and got != want:
            raise RuntimeError(f"Preserved workbook {lbl} changed: {got} != {want}")

    # Verify all 13 reused Stage 11.6 checkpoints by SHA-256 before starting
    s116_inv_path = args.repo_root / cfg["reused_stage_11_6_controls"]["inventory_csv_rel"]
    s116_ckpt_dir = art / cfg["reused_stage_11_6_controls"]["checkpoint_dir_rel"]
    with s116_inv_path.open(encoding="utf-8", newline="") as f:
        s116_inv_rows = list(csv.DictReader(f))
    if len(s116_inv_rows) != 13:
        raise RuntimeError(f"Expected 13 Stage 11.6 checkpoints in inventory, got {len(s116_inv_rows)}")
    for r in s116_inv_rows:
        cp = s116_ckpt_dir / f"{r['arm_id']}_fold_{r['fold']}.pt"
        if not cp.is_file():
            raise FileNotFoundError(f"Missing reused Stage 11.6 checkpoint: {cp}")
        got_h = _sha256(cp)
        if got_h != r["sha256"]:
            raise RuntimeError(f"Stage 11.6 ckpt hash mismatch for {cp.name}: {got_h} != {r['sha256']}")

    with (args.repo_root / "docs/publication/stage_11_6/training_history.csv").open(encoding="utf-8", newline="") as f:
        s116_hist = list(csv.DictReader(f))
    with (args.repo_root / "docs/publication/stage_11_6/ir_val600_comparison.csv").open(encoding="utf-8", newline="") as f:
        s116_ir_ref = list(csv.DictReader(f))

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_7_contrastive_distillation",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_7",
            tags=("publication", "stage-11-7", "contrastive-kd", "infonce", "vits16", "thermal-to-aos", "loso"),
        ),
        config={
            "stage": "11.7",
            "main_arms": list(MAIN_ARMS),
            "new_arms": list(cfg["arms"].keys()),
            "diagnostic_o6_ablations": list(cfg["diagnostic_o6_ablations"].keys()),
            "contrastive_defaults": cfg["contrastive_defaults"],
            "device": str(device),
            "protected_splits_locked": True,
            "stage_11_8_executed": False,
        },
        job_type="train_and_eval",
    )
    wandb_step_counter = [0]

    tmp_dir = Path(tempfile.mkdtemp(prefix="logxy_s11_7_"))
    try:
        # [1/7] Load frozen Teacher & cache FP32 ViT-S/16 grids once
        print("[1/7] Loading frozen Teacher (16C.7 ViT-S/16 Web) & verified Stage 11.6 controls...", flush=True)
        spec_v = _gbs("vits16_lvd1689m")
        v_cache = _vhbc(spec_v, local_files_only=args.local_files_only)
        if v_cache["safetensors_sha256"] != EXPECTED_VITS_WEB_SHA256:
            raise ValueError(f"ViT-S Web SHA-256 mismatch: {v_cache['safetensors_sha256']}")
        teacher, _ = _bdu("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        t_ckpt_path = out_root / cfg["teacher"]["trainable_ckpt_rel"]
        t_ckpt_sha = _sha256(t_ckpt_path)
        if t_ckpt_sha != EXPECTED_TEACHER_CKPT_SHA256:
            raise ValueError(f"Teacher ckpt SHA-256 mismatch: {t_ckpt_sha}")
        t_payload = torch.load(t_ckpt_path, map_location="cpu", weights_only=False)
        teacher.load_trainable_state_dict(t_payload["trainable_state"] if "trainable_state" in t_payload else t_payload)
        teacher.requires_grad_(False).to(device).eval()
        shared_bb = teacher.backbone

        ir_root = art / cfg["datasets"]["ir_dataset_rel"]
        tr = cfg["training"]
        i_tr_i, i_tr_m, _ = _s11_6._load_ir_arrays(ir_root, "train", "thermal_pseudo_mask", seed=int(tr["seed"]))
        i_ca_i, i_ca_m, i_ca_meta = _s11_6._load_ir_arrays(ir_root, "calibration", "thermal_pseudo_mask", seed=int(tr["seed"]))
        i_va_i, _, i_va_meta = _s11_6._load_ir_arrays(ir_root, "val", "box_mask", seed=int(tr["seed"]))
        i_tr_if = np.ascontiguousarray(i_tr_i[:, :, :, ::-1])
        i_tr_mf = np.ascontiguousarray(i_tr_m[:, :, :, ::-1])
        i_ca_ids, i_ca_gt, _, _ = _leg(ir_root, "calibration")
        i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id = _leg(ir_root, "val")
        val_ann_raw = json.loads((ir_root / "annotations/val.json").read_text(encoding="utf-8"))
        val_pose_by_ann = {int(a["id"]): str(a.get("pose") or (a.get("attributes") or {}).get("pose") or "unknown") for a in val_ann_raw["annotations"]}

        mm_ir_o, _ = _s11_6._extract_vits_grids(teacher, i_tr_i, tmp_dir / "ir_o.dat", device, label="IR tr_orig")
        mm_ir_f, _ = _s11_6._extract_vits_grids(teacher, i_tr_if, tmp_dir / "ir_f.dat", device, label="IR tr_flip")
        mm_ir_c, _ = _s11_6._extract_vits_grids(teacher, i_ca_i, tmp_dir / "ir_c.dat", device, label="IR cal100")
        mm_ir_v, _ = _s11_6._extract_vits_grids(teacher, i_va_i, tmp_dir / "ir_v.dat", device, label="IR val600")

        with torch.inference_mode():
            xb = torch.from_numpy(i_ca_i[:2]).to(device=device, dtype=torch.float32)
            gb = torch.from_numpy(np.array(mm_ir_c[:2], copy=True)).to(device=device, dtype=torch.float32)
            eq_diff = float((teacher(xb) - teacher.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])).abs().max().item())
        if eq_diff > 1e-5:
            raise RuntimeError(f"ViT-S cached vs online mismatch: {eq_diff:.3e}")

        # Build pixel-aligned MR-18C (R0_single_view <-> 10 AOS modes) pairs for O1..O6
        recon_root = art / cfg["datasets"]["mr18c_recon_rel"]
        r0_files = sorted(p.name for p in (recon_root / "R0_single_view").glob("*.png") if p.name.split("_")[1] in _POS)
        assert len(r0_files) == 30, f"Expected 30 positive viewpoints (O1..O6), got {len(r0_files)}"
        r0_imgs = np.stack([_s11_6._load_gray_rgb_320(recon_root / "R0_single_view" / fn) for fn in r0_files], axis=0)
        mm_r0, _ = _s11_6._extract_vits_grids(teacher, r0_imgs, tmp_dir / "r0.dat", device, label="MR-18C R0_single")
        r0_grids = np.array(mm_r0, copy=True)

        t_r0_feats: list[list[np.ndarray]] = [[], [], [], []]
        t_r0_probs_list: list[np.ndarray] = []
        with torch.inference_mode():
            for i0 in range(0, len(r0_imgs), 15):
                xb = torch.from_numpy(r0_imgs[i0 : i0 + 15]).to(device=device, dtype=torch.float32)
                gb = torch.from_numpy(r0_grids[i0 : i0 + 15]).to(device=device, dtype=torch.float32)
                fs = teacher.encode_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
                lg = _s11_6._decode_from_fapm(teacher, fs, (256, 320))
                t_r0_probs_list.append(torch.sigmoid(lg).cpu().numpy().astype(np.float32))
                for s in range(4):
                    t_r0_feats[s].append(fs[s].cpu().numpy().astype(np.float32))
        t_r0_feats_arr = [np.concatenate(t_r0_feats[s], axis=0) for s in range(4)]
        t_r0_probs_arr = np.concatenate(t_r0_probs_list, axis=0)

        pair_imgs_list, pair_meta_rows = [], []
        for r_idx, fn in enumerate(r0_files):
            sc = fn.split("_")[1]
            for mode in _MODES:
                p_path = recon_root / mode / fn
                if not p_path.is_file():
                    raise FileNotFoundError(f"Missing paired MR-18C image: {p_path}")
                pair_imgs_list.append(_s11_6._load_gray_rgb_320(p_path))
                pair_meta_rows.append({"r0_idx": r_idx, "scene": sc, "mode": mode, "file_name": fn})
        pair_imgs_aos = np.stack(pair_imgs_list, axis=0)
        mm_pair, _ = _s11_6._extract_vits_grids(teacher, pair_imgs_aos, tmp_dir / "pair_aos.dat", device, label="MR-18C 300 AOS pairs")
        pair_grids_aos = np.array(mm_pair, copy=True)
        pair_r0_map = np.asarray([m["r0_idx"] for m in pair_meta_rows], dtype=np.int64)
        pair_t_feats = [t_r0_feats_arr[s][pair_r0_map] for s in range(4)]
        pair_t_probs = t_r0_probs_arr[pair_r0_map]

        pose_cache_path = out_root / "mr25_geometric_multiview_detection/mr18c_pose_corrections_N32_R35.json"
        vp_list, frame_uint8, baseline_uint8, K = _s11_2._load_aos_non_test_dataset(data_root, out_root, pose_cache_path)
        src_keys = sorted(frame_uint8.keys())
        base_keys = sorted(baseline_uint8.keys())
        comb_u8 = [frame_uint8[k] for k in src_keys] + [baseline_uint8[k] for k in base_keys]
        comb_np = np.empty((len(comb_u8), 3, 256, 320), dtype=np.float32)
        for idx, u8 in enumerate(comb_u8):
            g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            comb_np[idx] = np.stack([g, g, g], axis=0)
        mm_aos_eval, dt_aos_feat = _s11_6._extract_vits_grids(teacher, comb_np, tmp_dir / "aos_eval.dat", device, label="AOS 1754 eval")
        aos_ms_img = (dt_aos_feat / len(comb_np)) * 1000.0

        # Load reused Stage 11.6 control states into memory
        states_by_arm_fold: dict[tuple[str, str], dict[str, Any]] = {}
        ckpt_inv_rows: list[dict[str, Any]] = []
        for r in s116_inv_rows:
            cp = s116_ckpt_dir / f"{r['arm_id']}_fold_{r['fold']}.pt"
            pl = torch.load(cp, map_location="cpu", weights_only=False)
            states_by_arm_fold[(r["arm_id"], r["fold"])] = pl["trainable_state"]

        # [2/7] Train Arm 2 (6 folds) + Arm 2b (6 folds) + 3 exploratory O6 ablations
        print("[2/7] Training Arm 2 (6 folds) + Arm 2b (6 folds) + 3 exploratory O6 ablations...", flush=True)
        cd = cfg["contrastive_defaults"]
        anchors_t = tuple(int(x) for x in cd["anchors_per_scale"])
        sal_thr = float(cd["salience_thr"])

        train_jobs: list[tuple[str, dict[str, Any], str]] = []
        for aid, acfg in cfg["arms"].items():
            for ft in acfg["folds"]:
                train_jobs.append((aid, acfg, ft))
        for aid, acfg in cfg["diagnostic_o6_ablations"].items():
            for ft in acfg["folds"]:
                train_jobs.append((aid, acfg, ft))

        all_hist: list[dict[str, Any]] = []
        for aid, acfg, ft in train_jobs:
            tr_scs = _vfd([s for s in _POS if s != ft], ft, empty_scenes=_EMP)
            p_idxs = [i for i, m in enumerate(pair_meta_rows) if m["scene"] in tr_scs]
            assert len(p_idxs) == 250, f"Expected 250 leak-free pairs for fold {ft}, got {len(p_idxs)}"
            cp_out = ckpt_dir / f"{aid}_fold_{ft}.pt"
            h_out = ckpt_dir / f"{aid}_fold_{ft}.hist.json"
            if args.skip_cached and cp_out.is_file() and h_out.is_file():
                pl = torch.load(cp_out, map_location="cpu", weights_only=False)
                st = pl["trainable_state"]
                h = json.loads(h_out.read_text(encoding="utf-8"))
                dt = float(pl.get("train_seconds", 0.0))
                print(f"    [reuse] {aid:24s} fold={ft:3s} | {cp_out.name}", flush=True)
            else:
                st, h, dt = _train_contrastive_student_fold(
                    shared_bb, spec_v,
                    arm_id=aid, fold_tag=ft,
                    lambda_feat=float(acfg["lambda_feat"]),
                    lambda_ctr=float(acfg["lambda_ctr"]),
                    temperature=float(acfg["temperature"]),
                    fn_cos_threshold=float(acfg["fn_cos_threshold"]),
                    neighbor_radius=int(acfg["neighbor_radius"]),
                    anchors_per_scale=anchors_t,
                    salience_thr=sal_thr,
                    tr_imgs_o=i_tr_i, tr_masks_o=i_tr_m, tr_imgs_f=i_tr_if, tr_masks_f=i_tr_mf,
                    mm_ir_o=mm_ir_o, mm_ir_f=mm_ir_f, ca_imgs=i_ca_i, ca_masks=i_ca_m, mm_ir_c=mm_ir_c,
                    pair_imgs_aos=pair_imgs_aos, pair_grids_aos=pair_grids_aos,
                    pair_teacher_feats=pair_t_feats, pair_teacher_probs=pair_t_probs, pair_indices=p_idxs,
                    device=device, epochs=int(tr["epochs"]), batch_size=int(tr["batch_size"]),
                    distill_bs=int(tr["distill_batch_size"]), lr=float(tr["lr"]),
                    weight_decay=float(tr["weight_decay"]), grad_clip=float(tr["grad_clip_norm"]),
                    seed=int(tr["seed"]), tracker=tracker, wandb_step_counter=wandb_step_counter,
                )
                torch.save({
                    "arm_id": aid, "fold": ft,
                    "lambda_feat": float(acfg["lambda_feat"]), "lambda_ctr": float(acfg["lambda_ctr"]),
                    "temperature": float(acfg["temperature"]),
                    "fn_cos_threshold": float(acfg["fn_cos_threshold"]),
                    "neighbor_radius": int(acfg["neighbor_radius"]),
                    "train_seconds": round(dt, 2), "trainable_state": st,
                }, cp_out)
                h_out.write_text(json.dumps(h, indent=2) + "\n", encoding="utf-8")
            states_by_arm_fold[(aid, ft)] = st
            all_hist.extend(h)
            ckpt_inv_rows.append({
                "arm_id": aid, "fold": ft,
                "lambda_feat": float(acfg["lambda_feat"]), "lambda_ctr": float(acfg["lambda_ctr"]),
                "temperature": float(acfg["temperature"]),
                "fn_cos_threshold": float(acfg["fn_cos_threshold"]),
                "neighbor_radius": int(acfg["neighbor_radius"]),
                "n_kd_pairs": len(p_idxs), "train_seconds": round(dt, 2), "sha256": _sha256(cp_out),
            })

        # [3/7] ForestPersonsIR val600 Evaluation (All 5 Arms + Stage 11.6 Parity Check)
        print("[3/7] Evaluating ForestPersonsIR val600 across all 5 arms (with S11.6 parity check)...", flush=True)
        ir_rows, ir_break_rows, froc_data = [], [], {}
        ir_sels: dict[str, dict[str, Any]] = {}
        ir_preds_ind: dict[str, dict[int, list[Any]]] = {}
        ir_preds_m64: dict[str, dict[int, list[Any]]] = {}
        matched_64 = {"mask_threshold": 0.30, "min_area": 64, "score_aggregation": "p90", "score_threshold": 0.99}
        s_model = _s11_6._build_fresh_vits_student(shared_bb, spec_v).to(device).eval()

        max_s116_ir_diff = 0.0
        for aid in MAIN_ARMS:
            ft = "all" if aid == "arm0_nodistill" else "O6"
            disp = ARM_DISPLAY[aid]
            s_model.load_trainable_state_dict(states_by_arm_fold[(aid, ft)])
            cp = _s11_6._infer_probs_vits_cached(s_model, i_ca_i, mm_ir_c, i_ca_meta, device)
            vp = _s11_6._infer_probs_vits_cached(s_model, i_va_i, mm_ir_v, i_va_meta, device)
            _, sels = _rcgs(aid, cp, i_ca_ids, i_ca_gt, mask_thresholds=_P7MT, min_areas=_P7MA, score_aggregations=_P7SA, score_thresholds=_P7ST, fp_budgets=_CFB)
            ir_sels[aid] = sels["0.425"]
            ri, bi, pi, fc = _s11_6._eval_ir_full(aid, disp, "cal_hpo_0.425", sels["0.425"], vp, i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id, val_pose_by_ann)
            rm, bm, pm, _ = _s11_6._eval_ir_full(aid, disp, "matched_area64_p90_thr99", matched_64, vp, i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id, val_pose_by_ann)
            ir_rows.extend([ri, rm]); ir_break_rows.extend(bm)
            ir_preds_ind[aid] = pi; ir_preds_m64[aid] = pm; froc_data[aid] = fc
            if aid in ("arm0_nodistill", "arm1_feat_kd", "arm1b_feat_prob_kd"):
                ref_m = next(r for r in s116_ir_ref if r["arm_id"] == aid and r["regime"] == "matched_area64_p90_thr99")
                for mk in ("AP", "AP25", "AP50", "AP75", "R50", "FP50_img"):
                    max_s116_ir_diff = max(max_s116_ir_diff, abs(float(rm[mk]) - float(ref_m[mk])))
            print(f"  IR a64 {disp:30s} | AP={rm['AP']:.4f} AP50={rm['AP50']:.4f} AP75={rm['AP75']:.4f} R50={rm['R50']:.4f} FP50={rm['FP50_img']:.4f} F1={rm['F1_50']:.4f}", flush=True)
        print(f"  [parity] Max Stage 11.6 IR matched_a64 diff = {max_s116_ir_diff:.5f}", flush=True)
        if max_s116_ir_diff > 1e-3:
            raise RuntimeError(f"Stage 11.6 parity check failed: max_diff={max_s116_ir_diff}")

        # [4/7] Strict Zero-Leakage Out-of-Fold Real AOS Evaluation (All 5 Arms, both cal_hpo & matched_a64)
        print("[4/7] Running strict zero-leakage OOF real AOS evaluation (5 arms × 6 folds × 1,754 frames)...", flush=True)
        aos_summary_rows, aos_oof_family_rows, aos_scene_rows, veg_rows = [], [], [], []
        oof_mr25_preds: dict[str, dict[str, list[Any]]] = {}
        oof_c2_preds: dict[str, dict[str, list[Any]]] = {}
        oof_mr25_thrs: dict[str, dict[str, float]] = {}
        oof_c2_thrs: dict[str, dict[str, float]] = {}
        align_accum: dict[str, dict[str, list[float]]] = {a: defaultdict(list) for a in MAIN_ARMS}
        align_l2_accum: dict[str, dict[str, list[float]]] = {a: defaultdict(list) for a in MAIN_ARMS}
        hm_store: dict[str, dict[str, np.ndarray]] = {}
        gal_store: dict[str, dict[str, Any]] = {}
        pos_vps = [v for v in vp_list if not v["is_empty"]]
        empty_vps = [v for v in vp_list if v["is_empty"]]
        gt_vp_map = {v["vp_id"]: v["gts"] for v in vp_list}
        ref_r0_mode = "P_glv_N32_R35_mm"
        fams = [("Single_A", "A_single_ref"), ("Integral_C2_N96", "C2_integral_posecorr_N96"), ("Canonical_F_N16_R55", "F_cons_rescue_N16_R55_orig_ctr")]

        t_sp_map, _ = _s11_6._aos_preds_from_model(teacher, comb_np, mm_aos_eval, src_keys, base_keys, device)
        for v in vp_list:
            if v["scene"] in ("O2", "O6", "F8") and v["scene"] not in gal_store:
                fk = f"{v['scene']}:{v['ref_idx']:04d}"
                gal_store[v["scene"]] = {"fk": fk, "vp": v, "p_teacher": t_sp_map[fk]}

        for aid in MAIN_ARMS:
            disp = ARM_DISPLAY[aid]
            for reg_name, cs in [("strict_oof_loso", ir_sels[aid]), ("matched_a64_oof_loso", matched_64)]:
                s_thr = float(cs["score_threshold"])
                cf = max(0.30, min(0.50, s_thr * 0.5))
                rt = min(0.995, max(s_thr, 0.995 if s_thr >= 0.98 else s_thr + 0.05))
                oof_preds: dict[str, dict[str, list[Any]]] = {fm: {} for fm, _ in fams}
                oof_thrs: dict[str, dict[str, float]] = {fm: {} for fm, _ in fams}
                oof_emp_fp: dict[str, list[float]] = {fm: [] for fm, _ in fams}
                f8_px, f10_px, f8_c64, f10_c64 = [], [], [], []
                fold_sc_rows: list[dict[str, Any]] = []

                for eval_sc in _POS:
                    ft = "all" if aid == "arm0_nodistill" else eval_sc
                    s_model.load_trainable_state_dict(states_by_arm_fold[(aid, ft)])
                    sp_map, bp_map = _s11_6._aos_preds_from_model(s_model, comb_np, mm_aos_eval, src_keys, base_keys, device)
                    _, lo, _, pmap, lthrs = _s11_3._eval_aos_3way_one(
                        aid, f"oof_{eval_sc}", sp_map, bp_map, vp_list, K,
                        mask_thr=float(cs["mask_threshold"]), min_area=int(cs["min_area"]),
                        score_agg=str(cs["score_aggregation"]), source_thr=s_thr,
                        conf_floor=cf, rescue_thr=rt, det_ms_per_img=aos_ms_img,
                    )
                    if reg_name == "strict_oof_loso":
                        if eval_sc in ("O2", "O6"):
                            gk = gal_store[eval_sc]["fk"]
                            gal_store[eval_sc][f"p_{aid}"] = sp_map[gk]
                        if eval_sc == "O6":
                            gk8 = gal_store["F8"]["fk"]
                            gal_store["F8"][f"p_{aid}"] = sp_map[gk8]
                            for esc, px_l, c_l in [("F8", f8_px, f8_c64), ("F10", f10_px, f10_c64)]:
                                for v in [x for x in vp_list if x["scene"] == esc]:
                                    pr = sp_map[f"{esc}:{v['ref_idx']:04d}"]
                                    px_l.append(float((pr >= 0.30).mean()))
                                    c_l.append(sum(1 for c in _comps(pr >= 0.30) if len(c) >= 64))

                    sc_vps = [v for v in pos_vps if v["scene"] == eval_sc]
                    for fm, arm_key in fams:
                        for v in sc_vps:
                            oof_preds[fm][v["vp_id"]] = pmap[arm_key][v["vp_id"]]
                        lo_row = next(r for r in lo if r["arm_family"] == fm.replace("_C2_N96", "_BC") and r["protocol"] == "6fold_LOSO_mean")
                        thr_sc = lthrs[eval_sc] if fm == "Canonical_F_N16_R55" else float(lo_row["selected_thr"])
                        oof_thrs[fm][eval_sc] = thr_sc
                        ev_e = _esar([], [p for v in empty_vps for p in pmap[arm_key][v["vp_id"]]], [v["vp_id"] for v in empty_vps], confidence_threshold=thr_sc)
                        oof_emp_fp[fm].append(float(ev_e["operating_by_iou"]["iou25"]["fp_per_image"]))

                    if reg_name == "strict_oof_loso":
                        ev_s = _esar(
                            [g for v in sc_vps for g in v["gts"]],
                            [p for v in sc_vps for p in oof_preds["Canonical_F_N16_R55"][v["vp_id"]]],
                            [v["vp_id"] for v in sc_vps], confidence_threshold=oof_thrs["Canonical_F_N16_R55"][eval_sc],
                        )
                        fold_sc_rows.append({
                            "arm_id": aid, "scene": eval_sc, "loso_thr": round(oof_thrs["Canonical_F_N16_R55"][eval_sc], 4),
                            "oof_R25": round(float(ev_s["operating_by_iou"]["iou25"]["recall"]), 4),
                            "oof_FP25_img": round(float(ev_s["operating_by_iou"]["iou25"]["fp_per_image"]), 4),
                            "oof_AP25": round(float(ev_s["ap_by_iou"]["AP25"]), 4),
                            "oof_AP50": round(float(ev_s["ap_by_iou"]["AP50"]), 4),
                        })
                        eval_p_idxs = [i for i, m in enumerate(pair_meta_rows) if m["scene"] == eval_sc and m["mode"] == ref_r0_mode]
                        with torch.inference_mode():
                            xa = torch.from_numpy(pair_imgs_aos[eval_p_idxs]).to(device=device, dtype=torch.float32)
                            ga = torch.from_numpy(pair_grids_aos[eval_p_idxs]).to(device=device, dtype=torch.float32)
                            sf_l = s_model.encode_from_semantic_grids(xa, [ga[:, li] for li in range(4)])
                            tf_l = [torch.from_numpy(pair_t_feats[s][eval_p_idxs]).to(device=device, dtype=torch.float32) for s in range(4)]
                            am = _cfam(sf_l, tf_l)
                            for sc_n, d in am.items():
                                align_accum[aid][sc_n].append(d["cos_sim_mean"])
                                align_l2_accum[aid][sc_n].append(d["std_l2_rmse"])
                            if eval_sc in ("O2", "O6"):
                                sf8 = F.normalize(sf_l[1].float(), p=2, dim=1)
                                tf8 = F.normalize(tf_l[1].float(), p=2, dim=1)
                                csim = (sf8 * tf8).sum(dim=1)[0].cpu().numpy()
                                hm_store.setdefault(eval_sc, {"img": (pair_imgs_aos[eval_p_idxs[0], 0] * 255).clip(0, 255).astype(np.uint8), "gt_boxes": []})
                                hm_store[eval_sc][f"cos_{aid}"] = csim
                                if not hm_store[eval_sc]["gt_boxes"]:
                                    vv = next(v for v in pos_vps if v["scene"] == eval_sc)
                                    hm_store[eval_sc]["gt_boxes"] = [[g.box[0] * 320 / 512, g.box[1] * 256 / 512, g.box[2] * 320 / 512, g.box[3] * 256 / 512] for g in vv["gts"]]

                if reg_name == "strict_oof_loso":
                    aos_scene_rows.extend(fold_sc_rows)
                    veg_rows.append({"arm_id": aid, "scene": "F8", "frac_px_ge_030": round(float(np.mean(f8_px)), 5), "comp_ge64_per_img_030": round(float(np.mean(f8_c64)), 2)})
                    veg_rows.append({"arm_id": aid, "scene": "F10", "frac_px_ge_030": round(float(np.mean(f10_px)), 5), "comp_ge64_per_img_030": round(float(np.mean(f10_c64)), 2)})
                    oof_mr25_preds[aid] = oof_preds["Canonical_F_N16_R55"]
                    oof_c2_preds[aid] = oof_preds["Integral_C2_N96"]
                    oof_mr25_thrs[aid] = oof_thrs["Canonical_F_N16_R55"]
                    oof_c2_thrs[aid] = oof_thrs["Integral_C2_N96"]

                for fm, _ in fams:
                    s_all_gt = [g for v in pos_vps for g in v["gts"]]
                    s_all_pr = [p for v in pos_vps for p in oof_preds[fm][v["vp_id"]]]
                    ev_p = _esar(s_all_gt, s_all_pr, [v["vp_id"] for v in pos_vps], confidence_threshold=0.5, fp_budgets=(0.425,))
                    tp_tot, fp_tot, gt_tot = 0, 0, len(s_all_gt)
                    for eval_sc in _POS:
                        sc_vps = [v for v in pos_vps if v["scene"] == eval_sc]
                        ev_sc = _esar([g for v in sc_vps for g in v["gts"]], [p for v in sc_vps for p in oof_preds[fm][v["vp_id"]]], [v["vp_id"] for v in sc_vps], confidence_threshold=oof_thrs[fm][eval_sc])
                        tp_tot += int(ev_sc["operating_by_iou"]["iou25"]["tp"])
                        fp_tot += int(ev_sc["operating_by_iou"]["iou25"]["fp"])
                    aos_oof_family_rows.append({
                        "arm_id": aid, "display": disp, "regime": reg_name, "family": fm,
                        "OOF_FROC25_pos30": round(float(ev_p["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
                        "OOF_AP25": round(float(ev_p["ap_by_iou"]["AP25"]), 4),
                        "OOF_AP50": round(float(ev_p["ap_by_iou"]["AP50"]), 4),
                        "OOF_R25": round(tp_tot / max(1, gt_tot), 4),
                        "OOF_FP25_pos30": round(fp_tot / max(1, len(pos_vps)), 4),
                        "OOF_empty_FP": round(float(np.mean(oof_emp_fp[fm])), 4),
                    })

                mr_r = next(r for r in aos_oof_family_rows if r["arm_id"] == aid and r["regime"] == reg_name and r["family"] == "Canonical_F_N16_R55")
                tag_suf = "OOF MR-25" if reg_name == "strict_oof_loso" else "OOF MR-25 a64"
                aos_summary_rows.append({
                    "display_label": f"{disp} ({tag_suf})", "model_key": aid, "regime": reg_name,
                    "FROC25_0425": mr_r["OOF_FROC25_pos30"], "AP25": mr_r["OOF_AP25"], "AP50": mr_r["OOF_AP50"],
                    "LOSO_R25": mr_r["OOF_R25"], "LOSO_FP25": mr_r["OOF_FP25_pos30"], "LOSO_empty_FP": mr_r["OOF_empty_FP"],
                })
                print(f"  AOS [{reg_name:20s}] {disp:30s} | FROC25={mr_r['OOF_FROC25_pos30']:.4f} AP25={mr_r['OOF_AP25']:.4f} AP50={mr_r['OOF_AP50']:.4f} | R25={mr_r['OOF_R25']:.4f} FP25={mr_r['OOF_FP25_pos30']:.4f} emp={mr_r['OOF_empty_FP']:.4f}", flush=True)

        # Separate preserved 40-vp reference baseline rows
        for lbl, mk, fr, ap25, ap50, lr25, lfp25, lemp in [
            ("ViT-S Web — MR-25 (16C.7 ref, 40-vp)", "vits16_web_ref", 0.9948, 0.9837, 0.3143, 0.9750, 0.3333, 0.0000),
            ("ConvNeXt-Tiny Web — MR-25 (11.5 ref, 40-vp)", "convnext_ref", 0.9896, 0.9711, 0.0955, 0.9550, 0.5000, 0.0500),
            ("ViT-L SAT-493M — MR-25 (11.2 ref, 40-vp)", "vitl16_sat_ref", 0.9688, 0.9603, 0.3223, 0.9250, 0.4667, 0.0000),
            ("DINOvTree-B QT — MR-25 (11.4 ref, 40-vp)", "dinovtree_qt_ref", 0.9635, 0.9723, 0.1572, 0.9355, 0.5000, 0.2167),
            ("Thermal YOLO11s — MR-25 (ref, 40-vp)", "yolo11s_ref", 0.4063, 0.6365, 0.4649, 0.3777, 0.5667, 0.0500),
        ]:
            aos_summary_rows.append({"display_label": lbl, "model_key": mk, "regime": "preserved_baseline", "FROC25_0425": fr, "AP25": ap25, "AP50": ap50, "LOSO_R25": lr25, "LOSO_FP25": lfp25, "LOSO_empty_FP": lemp})

        # [5/7] Exploratory Fold-O6 Temperature & FN-Guard Ablation + Alignment + Bootstrap
        print("[5/7] Running fold-O6 ablation, alignment summary & B=2,000 paired bootstrap...", flush=True)
        ablation_rows: list[dict[str, Any]] = []
        o6_eval_p_idxs = [i for i, m in enumerate(pair_meta_rows) if m["scene"] == "O6" and m["mode"] == ref_r0_mode]
        for aid, lbl, tau, fnt, nr in [
            ("diag_tau007", "τ=0.07\n(guard)", 0.07, 0.85, 1),
            ("arm2_contrastive_kd", "τ=0.10\n(Arm 2)", 0.10, 0.85, 1),
            ("diag_tau020", "τ=0.20\n(guard)", 0.20, 0.85, 1),
            ("diag_noguard", "τ=0.10\n(no guard)", 0.10, 1.01, 0),
        ]:
            s_model.load_trainable_state_dict(states_by_arm_fold[(aid, "O6")])
            vp_ab = _s11_6._infer_probs_vits_cached(s_model, i_va_i, mm_ir_v, i_va_meta, device)
            rm_ab, _, _, _ = _s11_6._eval_ir_full(aid, lbl.replace("\n", " "), "matched_area64_p90_thr99", matched_64, vp_ab, i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id, val_pose_by_ann)
            sp_ab, bp_ab = _s11_6._aos_preds_from_model(s_model, comb_np, mm_aos_eval, src_keys, base_keys, device)
            _, _, _, pmap_ab, lthrs_ab = _s11_3._eval_aos_3way_one(
                aid, "ab_O6", sp_ab, bp_ab, vp_list, K,
                mask_thr=0.30, min_area=64, score_agg="p90", source_thr=0.99,
                conf_floor=0.50, rescue_thr=0.995, det_ms_per_img=aos_ms_img,
            )
            sc_o6 = [v for v in pos_vps if v["scene"] == "O6"]
            ev_o6 = _esar([g for v in sc_o6 for g in v["gts"]], [p for v in sc_o6 for p in pmap_ab["F_cons_rescue_N16_R55_orig_ctr"][v["vp_id"]]], [v["vp_id"] for v in sc_o6], confidence_threshold=lthrs_ab["O6"])
            cl_all = []
            for esc in ("F8", "F10"):
                for v in [x for x in vp_list if x["scene"] == esc]:
                    pr = sp_ab[f"{esc}:{v['ref_idx']:04d}"]
                    cl_all.append(sum(1 for c in _comps(pr >= 0.30) if len(c) >= 64))
            with torch.inference_mode():
                xa = torch.from_numpy(pair_imgs_aos[o6_eval_p_idxs]).to(device=device, dtype=torch.float32)
                ga = torch.from_numpy(pair_grids_aos[o6_eval_p_idxs]).to(device=device, dtype=torch.float32)
                sf_l = s_model.encode_from_semantic_grids(xa, [ga[:, li] for li in range(4)])
                tf_l = [torch.from_numpy(pair_t_feats[s][o6_eval_p_idxs]).to(device=device, dtype=torch.float32) for s in range(4)]
                am = _cfam(sf_l, tf_l)
            ablation_rows.append({
                "arm_id": aid, "label": lbl.replace("\n", " "), "temperature": tau, "fn_cos_threshold": fnt, "neighbor_radius": nr,
                "ir_a64_AP": rm_ab["AP"], "ir_a64_AP75": rm_ab["AP75"], "ir_a64_R50": rm_ab["R50"], "ir_a64_FP50": rm_ab["FP50_img"],
                "oof_F4_cos": am["F4"]["cos_sim_mean"], "oof_F8_cos": am["F8"]["cos_sim_mean"], "oof_F16_cos": am["F16"]["cos_sim_mean"], "oof_F32_cos": am["F32"]["cos_sim_mean"],
                "o6_mr25_a64_R25": round(float(ev_o6["operating_by_iou"]["iou25"]["recall"]), 4),
                "o6_mr25_a64_FP25": round(float(ev_o6["operating_by_iou"]["iou25"]["fp_per_image"]), 4),
                "empty_clutter_mean": round(float(np.mean(cl_all)), 2),
            })

        align_rows = []
        for aid in MAIN_ARMS:
            for sc_n in ("F4", "F8", "F16", "F32"):
                align_rows.append({
                    "arm_id": aid, "scale": sc_n,
                    "cos_sim_mean": round(float(np.mean(align_accum[aid][sc_n])), 5),
                    "std_l2_rmse": round(float(np.mean(align_l2_accum[aid][sc_n])), 5),
                })

        contrasts = [
            ("arm0_nodistill", "arm2_contrastive_kd", "Arm2_minus_Arm0"),
            ("arm1_feat_kd", "arm2_contrastive_kd", "Arm2_minus_Arm1"),
            ("arm1b_feat_prob_kd", "arm2_contrastive_kd", "Arm2_minus_Arm1b"),
            ("arm0_nodistill", "arm2b_feat_contrastive_kd", "Arm2b_minus_Arm0"),
            ("arm1_feat_kd", "arm2b_feat_contrastive_kd", "Arm2b_minus_Arm1"),
            ("arm1b_feat_prob_kd", "arm2b_feat_contrastive_kd", "Arm2b_minus_Arm1b"),
            ("arm2_contrastive_kd", "arm2b_feat_contrastive_kd", "Arm2b_minus_Arm2"),
        ]
        boot_rows = []
        for ma, mb, clbl in contrasts:
            for reg_l, pd, ta_s, tb_s in [
                ("indep_cal0425", ir_preds_ind, float(ir_sels[ma]["score_threshold"]), float(ir_sels[mb]["score_threshold"])),
                ("matched_a64", ir_preds_m64, 0.99, 0.99),
            ]:
                ta, fa, fna, ga = _s11_3._per_image_counts_at_iou(i_va_ids, i_va_gt, pd[ma], ta_s, 0.50)
                tb, fb, fnb, gb = _s11_3._per_image_counts_at_iou(i_va_ids, i_va_gt, pd[mb], tb_s, 0.50)
                boot_rows.append({"contrast": clbl, "dataset": f"IR_val600_{reg_l}", "unit": "image_600", "metric": "R50", **_prb(ta, ga, tb, gb, num_resamples=args.bootstrap_resamples, seed=20261223)})
                boot_rows.append({"contrast": clbl, "dataset": f"IR_val600_{reg_l}", "unit": "image_600", "metric": "FP50_img", **_prb(fa, np.ones_like(fa), fb, np.ones_like(fb), num_resamples=args.bootstrap_resamples, seed=20261223)})
                boot_rows.append({"contrast": clbl, "dataset": f"IR_val600_{reg_l}", "unit": "image_600", "metric": "F1_50", **_pfb(ta, fa, fna, tb, fb, fnb, num_resamples=args.bootstrap_resamples, seed=20261223)})
            for tag_f, o_p, o_t in [("AOS_OOF_MR25", oof_mr25_preds, oof_mr25_thrs), ("AOS_OOF_Integral_C2", oof_c2_preds, oof_c2_thrs)]:
                tva, fva, gva, tvb, fvb, gvb = [], [], [], [], [], []
                sca: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
                scb: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
                for v in pos_vps:
                    vid, sc = v["vp_id"], v["scene"]
                    ta, fa, _, ga = _s11_3._per_image_counts_at_iou([vid], gt_vp_map, o_p[ma], o_t[ma][sc], 0.25)
                    tb, fb, _, gb = _s11_3._per_image_counts_at_iou([vid], gt_vp_map, o_p[mb], o_t[mb][sc], 0.25)
                    tva.append(ta[0]); fva.append(fa[0]); gva.append(ga[0]); tvb.append(tb[0]); fvb.append(fb[0]); gvb.append(gb[0])
                    sca[sc][0] += ta[0]; sca[sc][1] += fa[0]; sca[sc][2] += ga[0]; sca[sc][3] += 1.0
                    scb[sc][0] += tb[0]; scb[sc][1] += fb[0]; scb[sc][2] += gb[0]; scb[sc][3] += 1.0
                boot_rows.append({"contrast": clbl, "dataset": tag_f, "unit": "vp_30", "metric": "R25", **_prb(tva, gva, tvb, gvb, num_resamples=args.bootstrap_resamples, seed=20261223)})
                boot_rows.append({"contrast": clbl, "dataset": tag_f, "unit": "vp_30", "metric": "FP25_img", **_prb(fva, np.ones(len(fva)), fvb, np.ones(len(fvb)), num_resamples=args.bootstrap_resamples, seed=20261223)})
                scs = sorted(sca.keys())
                boot_rows.append({"contrast": clbl, "dataset": tag_f, "unit": "scene_6", "metric": "R25", **_prb([sca[s][0] for s in scs], [sca[s][2] for s in scs], [scb[s][0] for s in scs], [scb[s][2] for s in scs], num_resamples=args.bootstrap_resamples, seed=20261223)})
                boot_rows.append({"contrast": clbl, "dataset": tag_f, "unit": "scene_6", "metric": "FP25_img", **_prb([sca[s][1] for s in scs], [sca[s][3] for s in scs], [scb[s][1] for s in scs], [scb[s][3] for s in scs], num_resamples=args.bootstrap_resamples, seed=20261223)})

        # [6/7] Figures & Cumulative 60-sheet Publication Workbook
        print("[6/7] Generating 8 figures & cumulative 60-sheet publication workbook...", flush=True)
        heatmaps = [
            {
                "title": f"Unseen {sc} (OOF)", "img": hm_store[sc]["img"], "gt_boxes": hm_store[sc]["gt_boxes"],
                "cos_a0": hm_store[sc]["cos_arm0_nodistill"], "cos_a1": hm_store[sc]["cos_arm1_feat_kd"],
                "cos_a2": hm_store[sc]["cos_arm2_contrastive_kd"], "cos_a2b": hm_store[sc]["cos_arm2b_feat_contrastive_kd"],
            }
            for sc in ("O2", "O6")
        ]
        gallery = []
        for sc, lbl in [("O2", "AOS O2 (Unseen Pos)"), ("O6", "AOS O6 (Unseen Hard)"), ("F8", "AOS F8 (Unseen Empty)")]:
            vv = gal_store[sc]["vp"]
            u8 = np.asarray(Image.fromarray(frame_uint8[gal_store[sc]["fk"]], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
            gallery.append({
                "title": lbl, "img": u8,
                "gt_boxes": [[g.box[0] * 320 / 512, g.box[1] * 256 / 512, g.box[2] * 320 / 512, g.box[3] * 256 / 512] for g in vv["gts"]],
                "p_teacher": gal_store[sc]["p_teacher"],
                "p_arm1_feat_kd": gal_store[sc]["p_arm1_feat_kd"],
                "p_arm2_contrastive_kd": gal_store[sc]["p_arm2_contrastive_kd"],
                "p_arm2b_feat_contrastive_kd": gal_store[sc]["p_arm2b_feat_contrastive_kd"],
            })

        fig_names = _generate_figures(
            out_dir / "figures", all_hist, s116_hist, align_rows, ir_rows, froc_data,
            aos_summary_rows, aos_oof_family_rows, aos_scene_rows, veg_rows, ablation_rows, heatmaps, gallery,
        )

        n_sheets = _s11_6._build_cumulative_wb(
            args.workbook_in, args.workbook_out,
            {
                "S11_7_Ckpts": ckpt_inv_rows,
                "S11_7_Train_Hist": all_hist,
                "S11_7_Align_OOF": align_rows,
                "S11_7_IR_Val600": ir_rows,
                "S11_7_IR_Break": ir_break_rows,
                "S11_7_AOS_MR25": aos_summary_rows,
                "S11_7_AOS_OOF_Fam": aos_oof_family_rows,
                "S11_7_AOS_Scene": aos_scene_rows,
                "S11_7_Bootstrap": boot_rows,
                "S11_7_Empty_Veg": veg_rows,
                "S11_7_O6_Ablation": ablation_rows,
            },
        )
        wb117_out_sha = _sha256(args.workbook_out)

        # [7/7] Export sanitized CSVs (Unix LF) + JSON + online W&B tables
        print("[7/7] Exporting sanitized repo summaries & online W&B tables...", flush=True)
        _write_csv(repo_stage_dir / "checkpoint_inventory.csv", ckpt_inv_rows)
        _write_csv(repo_stage_dir / "training_history.csv", all_hist)
        _write_csv(repo_stage_dir / "feature_alignment_oof.csv", align_rows)
        _write_csv(repo_stage_dir / "ir_val600_comparison.csv", ir_rows)
        _write_csv(repo_stage_dir / "ir_val600_visibility_pose_seq.csv", ir_break_rows)
        _write_csv(repo_stage_dir / "aos_summary.csv", aos_summary_rows)
        _write_csv(repo_stage_dir / "aos_oof_families.csv", aos_oof_family_rows)
        _write_csv(repo_stage_dir / "aos_oof_per_scene.csv", aos_scene_rows)
        _write_csv(repo_stage_dir / "paired_bootstrap_ci.csv", boot_rows)
        _write_csv(repo_stage_dir / "empty_forest_vegetation_fp.csv", veg_rows)
        _write_csv(repo_stage_dir / "o6_temperature_fn_guard_ablation.csv", ablation_rows)

        def _lt(nm: str, rs: list[dict[str, Any]]) -> Any:
            ks = list(rs[0].keys())
            return tracker.log_table(nm, columns=ks, rows=[[r.get(k) for k in ks] for r in rs])

        t_ir = _lt("stage11_7_ir_val600", [r for r in ir_rows if r["regime"] == "matched_area64_p90_thr99"])
        t_aos = _lt("stage11_7_aos_summary", [r for r in aos_summary_rows if r["regime"] in ("strict_oof_loso", "preserved_baseline")])
        _lt("stage11_7_alignment_oof", align_rows)
        _lt("stage11_7_paired_bootstrap", boot_rows)
        _lt("stage11_7_o6_ablation", ablation_rows)
        tracker.log_native_bar("s11_7_aos_oof_r25", t_aos, label="display_label", value="LOSO_R25", title="Stage 11.7 AOS OOF LOSO R25")
        tracker.log_native_bar("s11_7_ir_a64_ap75", t_ir, label="display", value="AP75", title="Stage 11.7 IR val600 a64 AP75")

        total_sec = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.7",
            "experiment_id": "publication_stage_11_7_contrastive_distillation",
            "status": "completed_awaiting_approval",
            "distillation_type": "cross_representation_thermal_to_aos_contrastive",
            "teacher_backbone_sha256": v_cache["safetensors_sha256"],
            "teacher_ckpt_sha256": t_ckpt_sha,
            "student_trainable_params": 2924281,
            "online_vs_cached_max_abs_diff": eq_diff,
            "stage11_6_ir_parity_max_diff": round(max_s116_ir_diff, 6),
            "n_models_trained": len(ckpt_inv_rows),
            "n_reused_stage11_6_checkpoints": len(s116_inv_rows),
            "protected_ir_test_accessed": False,
            "protected_aos_test_accessed": False,
            "stage_11_8_executed": False,
            "preserved_116sheet_workbook_sha256": wb_digests["116-sheet"][0],
            "preserved_stage11_2_workbook_sha256": wb_digests["Stage 11.2"][0],
            "preserved_stage11_3_workbook_sha256": wb_digests["Stage 11.3"][0],
            "preserved_stage11_4_workbook_sha256": wb_digests["Stage 11.4"][0],
            "preserved_stage11_5_workbook_sha256": wb_digests["Stage 11.5"][0],
            "preserved_stage11_6_workbook_sha256": wb_digests["Stage 11.6"][0],
            "cumulative_workbook_name": args.workbook_out.name,
            "cumulative_workbook_sheets": n_sheets,
            "cumulative_workbook_sha256": wb117_out_sha,
            "ir_matched_a64_results": [r for r in ir_rows if r["regime"] == "matched_area64_p90_thr99"],
            "aos_oof_mr25": [r for r in aos_summary_rows if r["regime"] == "strict_oof_loso"],
            "aos_oof_mr25_a64": [r for r in aos_summary_rows if r["regime"] == "matched_a64_oof_loso"],
            "feature_alignment_oof": align_rows,
            "o6_ablation": ablation_rows,
            "figures": fig_names,
            "runtime_seconds": total_sec,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
        }
        (repo_stage_dir / "stage_11_7_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        tracker.update_summary({
            "cumulative_workbook_sheets": n_sheets,
            "n_models_trained": len(ckpt_inv_rows),
            "runtime_seconds": total_sec,
            "stage11_6_ir_parity_max_diff": round(max_s116_ir_diff, 6),
            "aos/arm2_oof_R25": next(r["LOSO_R25"] for r in aos_summary_rows if r["model_key"] == "arm2_contrastive_kd" and r["regime"] == "strict_oof_loso"),
            "aos/arm2b_oof_R25": next(r["LOSO_R25"] for r in aos_summary_rows if r["model_key"] == "arm2b_feat_contrastive_kd" and r["regime"] == "strict_oof_loso"),
        })
        print(f"[Stage 11.7] COMPLETE in {total_sec:.1f}s | wb={n_sheets} sheets ({wb117_out_sha[:12]}...) | W&B: {tracker.run_url}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
        tracker.finish()


if __name__ == "__main__":
    main()
