# Stage 11.8 — Pre-Implementation Specification Freeze

**Date:** December 24, 2026
**Stage:** `11.8` — Boundary Detection and Occlusion Analysis
**Scope Guard:** Evaluation-only (zero retraining). **Never** evaluates boundary accuracy against the Otsu thermal pseudo-masks used for training. **Stage 11.9, protected `TEST` splits (`ForestPersonsIR test1376`, `AOS F0–F7, F9, F11`), and manuscript writing remain strictly locked.**

---

## 1. Anti-Circularity Rule & Evidence Tiers

Dr. Davide Baroli hypothesized that `Dino U-Net`'s dramatic AOS advantage over box-supervised supervision (`FROC25 0.9948` vs `0.1719`) stems from recovering human silhouette boundaries under foliage. Because real `ForestPersonsIR` and `Zenodo 4024677` AOS lack pixel-level human segmentation masks, Stage 11.8 enforces **three strictly separated evidence tiers**:

1. **Tier 1 — Real Independent Person Mask Audit:** Programmatically checks all local datasets (`ForestPersonsIR val600`, `ForestPersons RGB val`, `AOS Zenodo 4024677`, `ISIC2016`). Non-person medical masks (`ISIC2016`) are explicitly excluded from human boundary claims. Zero unverified external masks are invented or downloaded.
2. **Tier 2 — Controlled Synthetic Volumetric Occlusion & Exact Articulated Silhouettes (`MR-29`):**
   - `28` occlusion sweep scenes (`7` nominal levels `[0%, 20%, 40%, 60%, 75%, 85%, 95%] × 4` seeds) + `4` `low_contrast_occ00` + `4` `hot310k_occ00` = **`36` scenes × `16` calibrated views (`576` frames, `108` articulated persons)**.
   - Exact ground-truth **amodal** and **unoccluded visible** human silhouettes (`visible = amodal & ~hit_canopy`) enable non-circular evaluation of:
     - Cheng et al. (CVPR 2021) **Boundary IoU** (`width = 2 px`), **Mask IoU**, **Dice**, **Boundary F1 (`tol = 2 px`)**, and **HD95**.
     - **Box-fill ratio** and **isoperimetric compactness** (`4πA/P²`) — directly quantifying whether `box_mask` predicts inflated rectangles while `pseudo_mask` recovers compact human shapes.
     - Failure decomposition across **binned blocked-ray fraction** (`[0–20%), [20–50%), [50–80%), [80–100%), 100% blind`), **low thermal contrast**, **hot `310 K` background**, and **oracle multi-view blind cells**.
   - Explicitly labeled **synthetic**; never equated to real dense-canopy UAV silhouette accuracy.
3. **Tier 3 — Real-World Box & Component-Geometry Proxy Diagnostics (NOT Silhouette Accuracy):**
   - **Tier 3A (`ForestPersonsIR val600`, `test1376` locked, matched `area=64, p90, thr=0.99`):** Visibility-stratified (`20%, 40%, 70%, 100%`) `R25/R50/R75/AP50/AP75/FP50/ctr_err50/area_ratio50`, GT fragmentation, multi-GT merging, and mutually exclusive FP error taxonomy (`loc_error_iou10_50`, `duplicate_fragment`, `warm_glare_fp`, `cool_canopy_clutter_fp`).
   - **Tier 3B (`Zenodo 4024677` real AOS, `O1..O6 + F8/F10`, protected `TEST` hard-blocked):** Per-scene occlusion/recall/FP, `min_area` sensitivity (`48` vs `64`), and `F8/F10` warm-hotspot vs. cool-canopy clutter sources. `Arm 1` and `Arm 2` use strictly out-of-fold LOSO checkpoints (`O1..O6`); the other 7 models run zero-shot (`pos30` matched denominator).

---

## 2. Reused Checkpoints (9 Models, Zero Retraining)

| Model ID | Display | Backbone / Source | Training Mode |
|---|---|---|---|
| `vits16_pseudo_16c7` | `ViT-S Web Pseudo (16C.7)` | `ViT-S/16 LVD-1689M` | Otsu pseudo-mask (ref) |
| `vits16_box_16c7` | `ViT-S Web Box-Mask (16C.7)` | `ViT-S/16 LVD-1689M` | Box-union mask control |
| `vitl16_sat_11_2` | `ViT-L SAT-493M (11.2)` | `ViT-L/16 SAT-493M` | Otsu pseudo-mask |
| `convnext_tiny_11_5` | `ConvNeXt-Tiny Web (11.5)` | `ConvNeXt-Tiny LVD-1689M` | Otsu pseudo-mask |
| `vitb16_web_11_4` | `ViT-B Web Base (11.4)` | `ViT-B/16 LVD-1689M` | Otsu pseudo-mask |
| `dinovtree_qt_11_4` | `DINOvTree-B QT Base (11.4)` | `DINOvTree-B QuebecTrees` | Otsu pseudo-mask |
| `arm0_nodistill_11_6` | `Arm 0: No-Distill (11.6)` | `ViT-S/16 LVD-1689M` | Fresh Stage 11.6 control |
| `arm1_feat_kd_11_6` | `Arm 1: Feat KD (11.6)` | `ViT-S/16 LVD-1689M` | Strict LOSO (`O6` on MR-29) |
| `arm2_ctr_kd_11_7` | `Arm 2: Contrastive KD (11.7)` | `ViT-S/16 LVD-1689M` | Strict LOSO (`O6` on MR-29) |

---

## 3. Preserved Artifacts

- All **7** prior workbooks preserved byte-identically (`116-sheet: 0d78e120...`, `11.2: 8d1543c8...`, `11.3: e1de0e68...`, `11.4: a23421c9...`, `11.5: 2bc6cadc...`, `11.6: e161d9c8...`, `11.7: 8616a8e1...`).
- New cumulative `71`-sheet workbook: `LogXY_Publication_Benchmark_Stage11_8.xlsx`.
