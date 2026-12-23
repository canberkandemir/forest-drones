# Stage 11.6 — Pre-Implementation Specification Freeze

**Date:** December 23, 2026
**Stage:** `11.6` — Non-Contrastive Teacher–Student Self-Distillation (Thermal Teacher → AOS Student)
**Scope Guard:** Strictly non-contrastive feature / soft-probability distillation. **Contrastive distillation (InfoNCE / CRD) is reserved for Stage 11.7.**

---

## 1. Cross-Representation vs. Cross-Modal Distinction

To preserve rigorous scientific terminology:
- **Stage 11.6 executes *cross-representation* distillation** within the LWIR thermal spectrum: the frozen teacher sees **sharp single-view thermal images** (`R0_single_view`, `512×512 → 256×320`), while the student sees **pixel-aligned occluded/reconstructed AOS thermal integral images** (`10` MR-18C modes per viewpoint, `512×512 → 256×320`). Both inputs share identical ImageNet normalization (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`) and **0.0 px coordinate misalignment** because every MR-18C integral reconstruction is projected into the exact reference pinhole camera of `R0_single_view`.
- **True cross-modal (`RGB ↔ Thermal`) distillation** introduces `2–4 px` homography/edge residual (`Zenodo 6382373`: median `3.162 px`; `Zenodo 4024677`: `H_th_to_rgb` `2–4 px`) and is **not** conflated with this pilot.

---

## 2. Zero-Leakage 6-Fold Scene-Disjoint LOSO Protocol

- **Paired unlabeled distillation pool** (`outputs/mr18c_aos_pose_correction/reconstructed_images/`):
  - `10` reconstruction modes per viewpoint: `U_glv_N16_R35_mm`, `U_glv_N32_R20_mm`, `U_glv_N32_R35_mm`, `U_glv_N32_R55_mm`, `U_glv_N64_R35_mm`, `U_glv_N96_R55_mm`, `P_glv_N16_R35_mm`, `P_glv_N32_R35_mm`, `P_glv_N64_R35_mm`, `P_glv_N96_R55_mm`.
  - Paired 1-to-1 with `R0_single_view` by exact filename (verified `40/40` exact filename matches across `21/21` subdirs).
- **Hard fold-disjointness rule (`verify_fold_disjointness`):**
  - For each held-out positive scene $s \in \{\text{O1, O2, O3, O4, O5, O6}\}$, training distillation draws **exclusively** from the `5` non-held-out positive scenes $\text{O}\setminus\{s\}$ (`25` viewpoints × `10` modes = **`250` unlabeled aligned pairs**).
  - Held-out scene $s$, empty-forest scenes `F8, F10`, and all protected TEST scenes `F0–F7, F9, F11` are **strictly excluded** from training.
  - Zero AOS ground-truth bounding boxes or person labels are ever used in training.
  - Out-of-fold (OOF) LOSO evaluation scores each `fold_s` model strictly on its unseen scene $s$ (threshold locked only on $\text{O}\setminus\{s\}$ at `≤ 0.425` FP/img) and strictly unseen empty scenes `F8, F10`.
- **Protected splits locked:** `ForestPersonsIR test1376` and `AOS F0–F7, F9, F11`.

---

## 3. Teacher, Student & Parameter Counts

| Role | Backbone | Decoder / Heads | Frozen Params | Trainable Params |
|---|---|---|---:|---:|
| **Frozen Teacher $T$** | `facebook/dinov3-vits16-pretrain-lvd1689m` (`4610ad75...`) | Phase 16C.6/16C.7 `DinoUNetInspired` (`2fede9b9...`) | `24,520,825` | `0` |
| **Student $S$ (All arms)** | `facebook/dinov3-vits16-pretrain-lvd1689m` (`4610ad75...`) | Fresh `DinoUNetInspired` (`SpatialPrior + CAF + FAPM + U-Net`) | `21,596,544` | `2,924,281` |

Caching rule: Frozen `ViT-S/16` semantic grids `(B, 384, 16, 20)` at blocks `(3,6,9,12)` are cached in FP32 (`eq_max_abs_diff = 0.00e+00`). All trainable layers (`spatial_prior`, `semantic_projections`, `fusions`, `fapm`, `decode16/8/4`, `full_resolution`) run live forward/backward on every step — **zero gradients bypassed**.

---

## 4. Controlled Experimental Arms & Loss Formulas

All arms use identical `seed = 20261210`, `10` epochs, `batch_size = 4`, `AdamW(lr=3e-4, wd=1e-4)`, `grad_clip = 5.0`, FP32, and supervised `ForestPersonsIR train400` Otsu pseudo-masks:

1. **Arm 0 (`arm0_nodistill`, Control):**
   $$\mathcal{L} = \mathcal{L}_{\text{seg}}(x_{\text{IR}}, y_{\text{IR}}), \quad \lambda_{\text{feat}} = 0, \quad \lambda_{\text{prob}} = 0$$
2. **Arm 1 (`arm1_feat_kd`, Primary Stage 11.6 Pilot, 6 strict LOSO folds):**
   $$\mathcal{L} = \mathcal{L}_{\text{seg}}(x_{\text{IR}}, y_{\text{IR}}) + 0.5 \cdot \frac{1}{4}\sum_{k \in \{4,8,16,32\}} \left[\left(1 - \cos(F^S_k(x_{\text{aos}}), \text{sg}[F^T_k(x_{\text{th}})])\right) + \text{MSE}\left(\hat{F}^S_k(x_{\text{aos}}), \text{sg}[\hat{F}^T_k(x_{\text{th}})]\right)\right]$$
   where $\hat{F}$ denotes per-sample per-channel spatial standardization.
3. **Arm 1b (`arm1b_feat_prob_kd`, Secondary Non-Contrastive Ablation, 6 strict LOSO folds):**
   Same as Arm 1 plus soft-probability BCE self-distillation:
   $$+ 0.25 \cdot \text{BCE}_{\text{logits}}\left(z^S(x_{\text{aos}}), \text{sg}[\sigma(z^T(x_{\text{th}}))]\right)$$

Reference-only notes (not retrained in Stage 11.6): `ConvNeXt-Tiny Web` (Stage 11.5: `IR AP75=0.8265`, `AOS FROC25=0.9896`, `CKA=0.19–0.38` vs `ViT-S`) and `ViT-L SAT-493M` (Stage 11.2: `IR AP75=0.8195`, `AOS FROC25=0.9688`) remain preserved external references; matching them as heterogeneous teachers is deferred pending Stage 11.6–11.7 homogeneous results.
