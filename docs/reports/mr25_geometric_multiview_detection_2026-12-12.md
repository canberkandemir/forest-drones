# MR-25 — Geometric Multi-View Person Detection and Detection-Level Fusion

**Date:** 2026-12-12  
**Status:** Completed (Bounded Geometric Multi-View Pilot on Already-Local AOS `TRAIN+VALID`; Zero Retraining; Zero Downloads; Protected `TEST` Strictly Excluded)  
**Primary W&B Run (Online, Aggregate-Only):** [`2buwj9cj`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2buwj9cj) *(prior aborted setup/path/cache-fix attempts recorded transparently: `u9843olp`, `40smh6st`, `6g1l9d5x`, `70zfhrbv`, `u1x5cixk`, `r028713n`, `cvcrhuk4`)*  
**Core Implementation:** [`src/forestpersons/mr25_multiview_fusion.py`](../../src/forestpersons/mr25_multiview_fusion.py), [`scripts/run_mr25_geometric_multiview_detection.py`](../../scripts/run_mr25_geometric_multiview_detection.py), [`tests/test_mr25_multiview_fusion.py`](../../tests/test_mr25_multiview_fusion.py)  
**Sanitized Repo Benchmarks:** [`mr25_geometric_multiview_detection_2026-12-12.json`](../benchmarks/mr25_geometric_multiview_detection_2026-12-12.json), [`mr25_synthetic_geometry_2026-12-12.csv`](../benchmarks/mr25_synthetic_geometry_2026-12-12.csv), [`mr25_overall_multiview_sar_2026-12-12.csv`](../benchmarks/mr25_overall_multiview_sar_2026-12-12.csv), [`mr25_scene_disjoint_loso_2026-12-12.csv`](../benchmarks/mr25_scene_disjoint_loso_2026-12-12.csv), [`mr25_per_scene_sar_2026-12-12.csv`](../benchmarks/mr25_per_scene_sar_2026-12-12.csv)  
**Cumulative Workbook (Local Artifacts):** `LogXY_Benchmark_20261212_mr25.xlsx` (`55` sheets; adds `MR25 Methods_N_R_SAR` and `MR25 LOSO_Syn_Cost`)

---

## 1. Executive Summary & Scientific Scope

**MR-25** investigates whether running fixed single-view thermal detectors independently across multiple calibrated UAV camera views and **geometrically fusing their projected bounding boxes in the reference camera coordinate frame** improves Search-and-Rescue (SAR) person recall under fixed false-positive budgets (`0.15–0.425` FP/image), relative to both single-view detection (**Method A**) and image-level Airborne Optical Sectioning (AOS) integral reconstruction (**Methods B, C1, C2** from MR-18B/C).

### Explicit Scope, Geometry & Evaluation Guardrails
1. **Approximate planar multi-view localization, NOT true 3D person detection:** Just as in MR-18B/C, the local AOS `RAW_lowresRGB` + `YOLO.zip` archives lack terrain DEMs, 3D human body annotations, and official virtual-camera metadata. Source-view detections are projected into the central reference camera via exact 3D ray–plane intersection onto the MR-18B GLV-optimized Synthetic Focal Plane (SFP) (`(d_opt, tx_opt, ty_opt)`), with explicit cheirality checks (`z_src > 0`, `z_ref > 0`). Off-plane target height (`~1.0–1.7 m`) introduces bounded parallax (`~f · B · h / d^2`) that is modeled explicitly rather than hidden.
2. **Annotation provenance caveat:** The `40` calibrated `TRAIN+VALID` viewpoints (`O1–O6` positive + `F8`, `F10` empty; `5` viewpoints per scene) contain **`192` verified reference-frame person annotations**. Because viewpoints within each scene overlap spatially, these `192` annotations represent **viewpoint-level ground-truth instances, NOT `192` distinct physical individuals** across the flights.
3. **Strict split isolation & zero retraining:** Protected AOS `TEST` scenes (`F0–F7, F9, F11`) remain hard-blocked by `assert_non_test_scene` and were never loaded or evaluated. Zero new model training and zero dataset downloads occurred.
4. **SAR metric discipline:** Standard COCO `AP` (`IoU 0.50:0.95`) is kept strictly separate from approximate SAR `AP25` (`IoU=0.25`); one-to-one matching and FP/image are computed independently per IoU threshold; descriptive FROC curves are kept strictly separate from source-locked and scene-disjoint calibration operating points (`TRAIN7 → VALID/O6` and `6-fold LOSO`).

### Headline Verified Verdict
- **Detection-level geometric fusion decisively outperforms BOTH single-view detection (`A`) AND image-level AOS integral reconstruction (`B`, `C1`, `C2`) across ALL SIX fixed thermal detectors (`6/6`) in strict 6-fold Leave-One-Scene-Out (LOSO) evaluation:**
  - **`DinoUNetInspired` Thermal Pseudo-Mask (`16C.7`)** jumps from `6-fold LOSO R25 = 0.8352` (`Single A`, `FP25 = 0.367`) and `0.8862` (`Pose-Corrected Integral C2 N=96`, `FP25 = 0.367`) to **`0.9750` (`F_cons_rescue_N16_R55`, `FP25 = 0.333`, `R50 = 0.5513`, `AP25 = 0.9682`)** — **`+14.0 pp` over Single-view and `+8.9 pp` over Integral C2 at a LOWER false-positive rate**, while running **`1.87×` faster than `C2`** (`420.4 ms/vp` vs. `785.0 ms/vp`). On pooled descriptive SAR metrics, `F_cons_rescue_N16_R55` reaches **`FROC25@0.425 = 0.9948` (`191/192` GTs, `FROC25@0.30 = 0.9948`, `AP25 = 0.9837`, `+18 / -1` net `+17` recovered reference-frame TPs)**, and `E_proj_wbf_N16_R55` achieves **`AP25 = 0.9878`, `FROC25@0.425 = 0.9792`, and `0.0` empty-scene FP/image** (100% elimination of `7.2` single-view empty-scene FPs on `F8/F10`).
  - **`MR-23 Arm C` (`DinoUNet` Pseudo-Mask)** surges from `6-fold LOSO R25 = 0.6162` (`A`) and `0.7946` (`C2`) to **`0.9633` (`F_cons_rescue_N16_R55`, `FROC25@0.425 = 0.9040`, `AP25 = 0.9700`)**, and transfers cleanly to `VALID/O6` (`FROC25@0.425 = 0.9091` vs. `0.4545 A` / `0.8182 C2`).
  - **`Thermal YOLO11s` — dramatic architectural contrast:** Image-level integral reconstruction **destroys** YOLO (`6-fold LOSO R25` collapses `0.2176 → 0.0660`, `FROC25: 0.2734 → 0.1062`) because integral blur creates a severe domain shift for a CNN trained on crisp thermal frames. By running YOLO strictly on native unblurred single views and fusing projected detections, **`F_cons_strict_N4_R35` rescues YOLO to `6-fold LOSO R25 = 0.4267` (`+20.9 pp` vs `A`, `+36.1 pp` vs `C1`), `R50 = 0.3519`, `AP50 = 0.4188`, `FROC25 = 0.4079`** at just `111.9 ms/vp`!
  - **`Thermal LoRA Full-MVR`**, **`Thermal Frozen Full-MVR`**, and **`DinoUNet Box-Mask (16C.7)`** all gain `+14.5 pp` to `+26.3 pp` in `6-fold LOSO R25` over Single-view and `+8.9 pp` to `+21.5 pp` over Integral fusion.
- **Crucial Negative / Nuanced Findings:**
  1. **MR-18C radiometric GLV camera pose correction (`kurmi_3dof`) does NOT improve detection-level geometric association (`16/18` model×method pairs slightly worse or flat):** adding `729 ms/vp` of GLV pose optimization increased `center_err25` by `+0.4–0.8 px` (`dino_unet_pseudo 2.45 → 3.01 px`, `yolo 3.10 → 3.84 px`) and lowered `AP50` (`0.328 → 0.252`) because GLV maximizes global background/canopy sharpness rather than metric camera pose accuracy.
  2. **Naive projected NMS (`Method D`) explodes false positives** (`dino_unet_pseudo N=32`: `FP25 2.775 → 23.950`, empty-scene FP `7.2 → 72.4`), confirming that independent multi-view evidence requires geometric consensus / baseline-weighted fusion (`E`/`F`/`G`).
  3. **Aperture baseline diversity (`R`) matters far more than redundant view count (`N`):** at fixed `N=16`, expanding aperture radius from `R=2.0 → 3.5 → 5.5` cut `dino_unet_pseudo E_proj_wbf` empty-scene FP from `3.5 → 0.5 → 0.0` while raising `FROC25@0.425` from `0.8958 → 0.9375 → 0.9792`, because wider baselines decorrelate canopy/ground clutter while preserving true focal-plane targets.
  4. **Box projection mode is architecture-dependent:** `corners` projection boosted `AP50` by **`+10.9` to `+16.0 pp`** on tight hot-core segmentation detectors (`dino_unet_pseudo E_proj_wbf AP50: 0.3280 → 0.4881`, `F_cons_rescue: 0.3416 → 0.4860`; `mr23_arm_c: 0.2914 → 0.4022`; `yolo: 0.4603 → 0.4957`) by expanding slightly under-sized masks (`area_ratio 0.522 → 0.545`), whereas `center_scale` stayed better for already over-sized FCOS detectors (`LoRA AP50: 0.3636 vs 0.3270`).

---

## 2. Geometry Audit & Experimental Design

### 2.1 Verified Real AOS Data & Exact View-Set Matching
- **Archive reuse:** Already-local `data/aos/raw_lowres/RAW_lowresRGB` (`512×512` rectified FLIR thermal TIFFs + COLMAP `poses_first.json` / `poses_second.json`) and `data/aos/downloads/YOLO.zip` (`SARAOS/img` verified reference-frame labels).
- **Exact radiometric consistency:** Every source thermal frame uses the exact MR-18B/C scene-level `0.5–99.5` percentile + `minmax` `uint8` conversion so reference frame `ref_idx` is pixel-identical to MR-18C's `R0_single_view`.
- **Matched view sets (`1,594` unique source frames cached across `40` viewpoints):**
  - `N=32, R=3.5`: exact same 32 source views used to render MR-18C `B_integral_uncorr_N32` (`U_glv_N32_R35_mm`) and `C1_integral_posecorr_N32` (`P_glv_N32_R35_mm`), guaranteeing an apples-to-apples comparison between image-level and detection-level fusion.
  - Nested spatially-spread subsets `N=4 ⊂ N=8 ⊂ N=16 ⊂ N=32` at `R=3.5` (always retaining `ref_idx`).
  - Decoupled aperture sets `R ∈ {2.0, 3.5, 5.5}` at fixed `N=16`.
- **Six SHA-256-verified fixed thermal checkpoints (zero retraining; cached once on `1,594` source + `160` MR-18C baseline frames = `1,754` images):**

| Model ID | SHA-256 (first 12) | Source Thr | Measured `ms/img` (M4 MPS) | Peak Device MiB |
|---|---|---:|---:|---:|
| `thermal_frozen_full_mvr` | `62f8b89a78b3` | `0.61` | `165.09` | `1348.8` |
| `thermal_lora_full_mvr` | `1c9b9d142676` | `0.58` | `167.69` | `1372.8` |
| `thermal_yolo11s` (`.venv-yolo`) | `92258ecd8701` | `0.02` | `27.33` | `2145.2` |
| `dino_unet_pseudo_16c7` | `2fede9b939e6` | `0.99` | `25.77`* | `1344.6` |
| `dino_unet_box_16c7` | `4810e3633e01` | `0.97` | `24.76`* | `1344.6` |
| `mr23_arm_c_pseudo` | `84f5fa05913a` | `0.96` | `24.88`* | `1344.6` |

*\*All three `256×320` Dino U-Net decoders shared one batched (`bs=8`) frozen DINOv3 ViT-S/16 pass per image; reported `ms/img` reflects realistic standalone backbone + decoder + connected-component latency.*

### 2.2 Baseline-Independence & Fusion Formulations
- **Preventing correlated-view double-counting:** Each cluster's contributing camera centers `{C_i}` are weighted by a radial Gaussian kernel `w_i = 1 / Σ_j exp(-||C_i - C_j||^2 / (2 l^2))` (`l = 0.65` COLMAP units), yielding smooth effective view support `N_eff = Σ_i w_i ∈ [1, M]` and greedy baseline-separated count `n_distinct`. Within-view duplicate detections are eliminated during greedy confidence-ordered association (`IoU ≥ 0.25` or center distance `≤ 18 px`, retaining at most 1 detection per view per cluster).
- **Seven compared methods:**
  - **A (`A_single_ref`):** Single central reference view (`N=1`).
  - **B (`B_integral_uncorr_N32`):** Uncorrected MR-18C GLV integral (`N=32, R=3.5`).
  - **C1 / C2 (`C1_integral_posecorr_N32`, `C2_integral_posecorr_N96`):** Pose-corrected MR-18C GLV integrals (`N=32, R=3.5` matched-N and `N=96, R=5.5` MR-18C best).
  - **D (`D_proj_nms`):** Projected source-view boxes + greedy NMS.
  - **E (`E_proj_wbf`):** Baseline-independence-weighted Boxes Fusion with soft support saturation.
  - **F1 / F2 (`F_cons_strict` / `F_cons_rescue`):** Multi-view distinct-baseline consensus (`n_distinct ≥ 2`) without vs. with high-confidence single-view rescue.
  - **G (`G_vis_geom_fusion`):** FoV-visibility + height-parallax uncertainty (`exp(-0.5 (σ_p / 14)^2)`) + baseline-independence weighted fusion with noisy-OR corroboration and visibility-fraction normalization.

---

## 3. Controlled Synthetic Geometric Validation (Section 4)

A `4×4` (`N=16`) calibrated synthetic camera grid (`3` deterministic seeds, `6` known ground-truth targets including Target `#6` visible **only** through a single foliage gap in one non-reference view, `45–70%` per-view occlusion, `20%` within-view duplicates, and `2` random background FPs per view) validated exact geometry and failure modes before touching real AOS frames:

| Synthetic Regime | `corners` / `center_scale` Mean Proj Err (`px`) | `A_single` `AP25 / R25 / FP25` | `D_proj_nms` `R25 / FP25` | `E_proj_wbf` `AP25 / R25 / FP25` | `F_strict` `R25 / FP25 / sGap` | `F_rescue` `R25 / FP25 / sGap` | `G_vis_geom` `AP25 / AP50 / R25 / FP25` |
|---|---:|---|---|---|---|---|---|
| `accurate_h0` (`h=0 m`) | `0.00 / 0.00` | `0.477 / 0.500 / 1.67` | `1.000 / 18.00` | `1.000 / 0.778 / 0.00` | `0.833 / 0.00 / 0.00` | **`1.000 / 0.00 / 1.00`** | `0.992 / 0.992 / 0.944 / 0.00` |
| `accurate_h15` (`h=1.5 m` mismatch) | `21.41 / 21.41` | `0.505 / 0.500 / 1.00` | `0.944 / 24.33` | `0.720 / 0.556 / 0.67` | `0.722 / 4.33 / 0.33` | `0.833 / 5.33 / 0.67` | **`0.743 / 0.194 / 0.778 / 2.67`** |
| `trans_err_025m` (`σ_t=0.25 m`) | `17.30 / 17.30` | `0.477 / 0.500 / 1.00` | `0.833 / 28.00` | `0.674 / 0.667 / 2.00` | `0.667 / 4.67 / 0.00` | `0.778 / 6.67 / 0.00` | **`0.742 / 0.340 / 0.778 / 4.33`** |
| `rot_err_12deg` (`σ_r=1.2°`) | `18.96 / 18.95` | `0.535 / 0.556 / 1.67` | `0.833 / 30.33` | `0.700 / 0.611 / 1.33` | `0.778 / 2.67 / 0.00` | `0.833 / 5.67 / 0.33` | **`0.718 / 0.325 / 0.778 / 2.67`** |
| `combined_err_heavy_occ70` | `22.21 / 22.21` | `0.505 / 0.500 / 2.00` | `0.611 / 26.67` | `0.465 / 0.278 / 1.33` | `0.500 / 3.33 / 0.00` | `0.556 / 5.67 / 0.33` | **`0.552 / 0.263 / 0.611 / 3.33`** |

**Key synthetic diagnostics:** (1) Exact ray–plane projection achieves `0.000 px` error and `0.985` projected IoU on `h=0 m`; (2) `F_consensus_strict` discards single-gap target `#6` (`0.00` survival) while `F_consensus_rescue` recovers it (`1.00` survival, `0.00` FP); (3) `h=1.5 m` off-plane height mismatch introduces `21.4 px` parallax that drops strict `R50` sharply (`0.278`) while preserving approximate SAR `R25` (`0.778–0.833`), explaining why SAR IoU25 evaluation is geometrically natural for planar multi-view projection; (4) `G_vis_geom_fusion` leads `AP25` and `AP50` across all four perturbed synthetic regimes.

---

## 4. Real AOS Multi-View Results (`40` Calibrated Viewpoints, `192` Reference-Frame GTs)

### 4.1 Best Overall & Detection-Level Fusion Comparison Across All 6 Fixed Thermal Detectors
*(Pooled descriptive SAR metrics across `O1–O6` + empty `F8/F10`; `R25/FP25` at source-locked threshold; `FROC25/50` from full ranked predictions)*

| Fixed Thermal Detector | Arm | `N` | `R` | `AP25` | `AP50` | Locked `R25` | Locked `FP25` | `FROC25 @0.425` | `FROC25 @0.30` | `FROC50 @0.425` | Empty `FP/img` (`F8/F10`) | Net Rec25 (`+rec/-lost`) | `ms / vp` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dino_unet_pseudo_16c7`** | `A_single_ref` | 1 | 0.0 | `0.8616` | `0.3264` | `0.9062` | `2.775` | `0.8229` | `0.7604` | `0.1146` | `7.2` | `0` | `25.8` |
| `dino_unet_pseudo_16c7` | `B_integral_uncorr_N32` | 32 | 3.5 | `0.8879` | `0.3753` | `0.9219` | `2.475` | `0.8854` | `0.8333` | `0.1823` | `5.8` | `+3 (+6/-3)` | `37.8` |
| `dino_unet_pseudo_16c7` | `C1_integral_posecorr_N32` | 32 | 3.5 | `0.8780` | `0.2445` | `0.9115` | `2.425` | `0.8750` | `0.8490` | `0.0938` | `5.7` | `+1 (+4/-3)` | `767.0` |
| `dino_unet_pseudo_16c7` | `C2_integral_posecorr_N96` | 96 | 5.5 | `0.9088` | `0.2659` | `0.9219` | `2.125` | `0.8854` | `0.8854` | `0.1042` | `4.4` | `+3 (+7/-4)` | `785.0` |
| `dino_unet_pseudo_16c7` | `D_proj_nms_N16_R35_orig_ctr` | 16 | 3.5 | `0.9012` | `0.2402` | `0.9896` | `15.650` | `0.7656` | `0.6771` | `0.0573` | `45.8` | `+16 (+17/-1)` | `419.1` |
| `dino_unet_pseudo_16c7` | `E_proj_wbf_N16_R35_orig_cor` | 16 | 3.5 | `0.9588` | **`0.4881`** | `0.9375` | `0.475` | `0.9375` | `0.9323` | `0.1927` | `0.5` | `+6 (+14/-8)` | `418.2` |
| `dino_unet_pseudo_16c7` | `E_proj_wbf_N16_R55_orig_ctr` | 16 | 5.5 | **`0.9878`** | `0.3202` | `0.9219` | **`0.225`** | `0.9792` | `0.9688` | `0.1302` | **`0.0`** | `+3 (+15/-12)` | `420.4` |
| **`dino_unet_pseudo_16c7`** | **`F_cons_rescue_N16_R55_orig_ctr`** | **16** | **5.5** | **`0.9837`** | `0.3143` | **`0.9948`** | `0.475` | **`0.9948`** | **`0.9948`** | `0.0885` | `0.3` | **`+17 (+18/-1)`** | **`420.4`** |
| `dino_unet_pseudo_16c7` | `G_vis_geom_N16_R35_orig_ctr` | 16 | 3.5 | `0.8899` | `0.2847` | `0.0990` | `0.000` | `0.6510` | `0.5885` | `0.0521` | `0.0` | `-155 (+1/-156)` | `431.3` |
| **`mr23_arm_c_pseudo`** | `A_single_ref` | 1 | 0.0 | `0.8410` | `0.2081` | `0.9427` | `1.800` | `0.6094` | `0.5104` | `0.0625` | `3.8` | `0` | `24.9` |
| `mr23_arm_c_pseudo` | `C2_integral_posecorr_N96` | 96 | 5.5 | `0.8966` | `0.2640` | `0.9427` | `1.225` | `0.7969` | `0.6719` | `0.0729` | `1.7` | `0 (+6/-6)` | `784.2` |
| `mr23_arm_c_pseudo` | `E_proj_wbf_N16_R35_orig_ctr` | 16 | 3.5 | `0.9578` | `0.2914` | `0.9479` | `0.450` | `0.9479` | `0.9062` | `0.1250` | `0.2` | `+1 (+6/-5)` | `408.5` |
| **`mr23_arm_c_pseudo`** | **`F_cons_rescue_N16_R55_orig_ctr`** | **16** | **5.5** | **`0.9663`** | `0.1838` | **`0.9792`** | `0.800` | **`0.9740`** | **`0.9531`** | `0.0625` | `0.7` | **`+7 (+10/-3)`** | **`408.0`** |
| **`thermal_yolo11s`** | `A_single_ref` | 1 | 0.0 | `0.4141` | `0.2320` | `0.5052` | `3.425` | `0.2396` | `0.1979` | `0.1406` | `1.8` | `0` | `27.3` |
| `thermal_yolo11s` | `B_integral_uncorr_N32` | 32 | 3.5 | `0.0302` | `0.0096` | `0.0573` | `2.575` | `0.0000` | `0.0000` | `0.0000` | `2.3` | `-86 (+1/-87)` | `39.3` |
| `thermal_yolo11s` | `C1_integral_posecorr_N32` | 32 | 3.5 | `0.2103` | `0.1131` | `0.2865` | `2.600` | `0.0573` | `0.0417` | `0.0573` | `2.6` | `-42 (+8/-50)` | `768.6` |
| **`thermal_yolo11s`** | **`F_cons_strict_N4_R35_orig_ctr`** | **4** | **3.5** | **`0.5886`** | `0.3994` | `0.6250` | `1.975` | **`0.4688`** | **`0.4375`** | **`0.2708`** | **`0.6`** | **`+23 (+35/-12)`** | **`111.9`** |
| `thermal_yolo11s` | `F_cons_rescue_N16_R35_orig_cor` | 16 | 3.5 | `0.6460` | **`0.4957`** | `0.8177` | `7.550` | `0.4531` | `0.4271` | `0.2604` | `4.2` | `+60 (+63/-3)` | `446.5` |
| **`thermal_lora_full_mvr`** | `A_single_ref` | 1 | 0.0 | `0.5106` | `0.1912` | `0.3021` | `0.850` | `0.1042` | `0.0573` | `0.0000` | `0.3` | `0` | `167.7` |
| `thermal_lora_full_mvr` | `C1_integral_posecorr_N32` | 32 | 3.5 | `0.5294` | `0.2064` | `0.2760` | `0.750` | `0.1458` | `0.1094` | `0.0208` | `0.1` | `-5 (+16/-21)` | `909.0` |
| **`thermal_lora_full_mvr`** | **`E_proj_wbf_N4_R35_orig_ctr`** | **4** | **3.5** | **`0.6540`** | `0.2590` | `0.1719` | `0.325` | **`0.3594`** | `0.1510` | `0.0365` | **`0.0`** | `-25 (+5/-30)` | **`685.9`** |
| `thermal_lora_full_mvr` | `G_vis_geom_N16_R35_orig_ctr` | 16 | 3.5 | `0.6627` | `0.3080` | `0.6667` | `1.000` | `0.3021` | `0.1458` | `0.0260` | `0.2` | `+70 (+75/-5)` | `2813.2` |
| **`thermal_frozen_full_mvr`** | `A_single_ref` | 1 | 0.0 | `0.4777` | `0.2184` | `0.1979` | `0.625` | `0.1458` | `0.1042` | `0.0260` | `0.1` | `0` | `165.1` |
| `thermal_frozen_full_mvr` | `C2_integral_posecorr_N96` | 96 | 5.5 | `0.5158` | `0.2101` | `0.2135` | `0.625` | `0.1562` | `0.0990` | `0.0208` | `0.8` | `+3 (+15/-12)` | `924.4` |
| **`thermal_frozen_full_mvr`** | **`F_cons_strict_N4_R35_orig_ctr`** | **4** | **3.5** | **`0.6265`** | `0.2472` | `0.2188` | `0.375` | **`0.3177`** | `0.1823` | `0.0469` | **`0.0`** | `+4 (+21/-17)` | **`677.5`** |
| **`dino_unet_box_16c7`** | `A_single_ref` | 1 | 0.0 | `0.2887` | `0.1383` | `0.4010` | `1.550` | `0.1302` | `0.0781` | `0.0573` | `2.0` | `0` | `24.8` |
| `dino_unet_box_16c7` | `B_integral_uncorr_N32` | 32 | 3.5 | `0.3310` | `0.1554` | `0.4479` | `1.425` | `0.1875` | `0.1146` | `0.0885` | `1.7` | `+9 (+25/-16)` | `36.8` |
| **`dino_unet_box_16c7`** | **`G_vis_geom_N16_R20_orig_ctr`** | **16** | **2.0** | **`0.5436`** | **`0.2781`** | `0.0417` | `0.000` | **`0.3750`** | **`0.3281`** | **`0.1979`** | **`0.0`** | `-69 (+0/-69)` | `414.9` |

*(Note why `G_vis_geom` has low source-locked `R25` on `dino_unet_pseudo`/`box`: `G`'s noisy-OR & visibility weighting re-scales output scores below `0.97–0.99`, so source-locked `0.99` cuts off detections while ranked `FROC25` reveals true discrimination; on `dino_unet_pseudo`, noisy-OR also saturates `0.99+` inputs near `1.0`, making `E_proj_wbf` and `F_cons` strictly superior.)*

---

### 4.2 Strict Scene-Disjoint Calibration (`TRAIN7 → VALID/O6` & `6-Fold LOSO`)
Every arm & operating threshold below was selected **strictly on calibration scenes** (`≤0.425` or `≤0.30` FP/image at `IoU=0.25`, never peeking at the held-out evaluation scene):

| Model | Family | `6-Fold LOSO` Modal Selected Arm | `LOSO R25` | `LOSO FP25` | `LOSO R50` | `LOSO AP25` | `LOSO AP50` | `LOSO FROC25 @0.425` | `TRAIN7→O6` (`≤0.425`) `R25 / FP25 / FROC25` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`dino_unet_pseudo_16c7`** | `Single_A` | `A_single_ref` | `0.8352` | `0.367` | `0.4854` | `0.8686` | `0.3536` | `0.7988` | `0.7273 / 1.000 / 0.3636` |
| `dino_unet_pseudo_16c7` | `Integral_BC` | `C2_integral_posecorr_N96` | `0.8862` | `0.367` | `0.4567` | `0.9225` | `0.3227` | `0.9126` | `0.9545 / 1.000 / 0.9545` |
| **`dino_unet_pseudo_16c7`** | **`DetFusion_DG`** | **`F_cons_rescue_N16_R55_orig_ctr`** | **`0.9750`** | **`0.333`** | **`0.5513`** | **`0.9682`** | **`0.3667`** | `0.8697` | **`1.0000`** (`R50=0.500`) / `1.000` / `0.3182`* |
| **`mr23_arm_c_pseudo`** | `Single_A` | `A_single_ref` | `0.6162` | `0.500` | `0.2993` | `0.8795` | `0.2731` | `0.7038` | `0.5000 / 0.600 / 0.4545` |
| `mr23_arm_c_pseudo` | `Integral_BC` | `C2_integral_posecorr_N96` | `0.7946` | `0.467` | `0.4365` | `0.9257` | `0.3245` | `0.8182` | `0.5455 / 0.000 / 0.8182` |
| **`mr23_arm_c_pseudo`** | **`DetFusion_DG`** | **`F_cons_rescue_N16_R55_orig_ctr`** | **`0.9633`** | `0.600` | **`0.4437`** | **`0.9700`** | `0.2804` | **`0.9040`** | **`1.0000 / 1.000 / 0.9091`** |
| **`thermal_yolo11s`** | `Single_A` | `A_single_ref` | `0.2176` | `0.533` | `0.1727` | `0.4323` | `0.2646` | `0.2734` | `0.0455 / 0.800 / 0.0000` |
| `thermal_yolo11s` | `Integral_BC` | `C1_integral_posecorr_N32` | `0.0660` | `0.367` | `0.0626` | `0.3105` | `0.2019` | `0.1062` | `0.0000 / 0.200 / 0.0000` |
| **`thermal_yolo11s`** | **`DetFusion_DG`** | **`F_cons_strict_N4_R35_orig_ctr`** | **`0.4267`** | `0.600` | **`0.3519`** | **`0.5591`** | **`0.4188`** | **`0.4079`** | **`0.0909 / 0.800 / 0.0000`** |
| **`thermal_lora_full_mvr`** | `Single_A` | `A_single_ref` | `0.1129` | `0.533` | `0.0509` | `0.5981` | `0.2718` | `0.1249` | `0.2273 / 1.000 / 0.0455` |
| `thermal_lora_full_mvr` | `Integral_BC` | `C1_integral_posecorr_N32` | `0.1609` | `0.633` | `0.0955` | `0.6154` | `0.3236` | `0.2230` | `0.2273 / 1.000 / 0.0909` |
| **`thermal_lora_full_mvr`** | **`DetFusion_DG`** | **`E_proj_wbf_N4_R35_orig_ctr`** | **`0.3762`** | `0.600` | **`0.2508`** | **`0.7101`** | **`0.3314`** | **`0.3712`** | **`0.4091 / 1.200 / 0.0455`** |
| **`thermal_frozen_full_mvr`** | `Single_A` | `A_single_ref` | `0.1286` | `0.633` | `0.0716` | `0.5592` | `0.2766` | `0.1410` | `0.0455 / 0.800 / 0.0000` |
| `thermal_frozen_full_mvr` | `Integral_BC` | `C1_integral_posecorr_N32` | `0.1048` | `0.467` | `0.0526` | `0.5765` | `0.2687` | `0.1414` | `0.1364 / 0.600 / 0.1364` |
| **`thermal_frozen_full_mvr`** | **`DetFusion_DG`** | **`F_cons_strict_N4_R35_orig_ctr`** | **`0.2731`** | `0.733` | **`0.1533`** | **`0.6642`** | **`0.2995`** | **`0.2168`** | **`0.4545 / 1.000 / 0.0455`** |
| **`dino_unet_box_16c7`** | `Single_A` | `A_single_ref` | `0.1245` | `0.400` | `0.0908` | `0.3960` | `0.2124` | `0.2195` | `0.1818 / 0.400 / 0.3182` |
| `dino_unet_box_16c7` | `Integral_BC` | `B_integral_uncorr_N32` | `0.1906` | `0.400` | `0.1496` | `0.4468` | `0.2422` | `0.2765` | `0.2727 / 0.200 / 0.4091` |
| **`dino_unet_box_16c7`** | **`DetFusion_DG`** | **`G_vis_geom_N16_R20_orig_ctr`** | **`0.2791`** | `0.467` | **`0.2075`** | **`0.6291`** | **`0.3233`** | **`0.4267`** | `0.0909 / 0.000 / 0.7273` |

*\*Honest `VALID/O6` caveat (`N=5` viewpoints, `22` GT): `dino_unet_pseudo F_cons_rescue_N16_R55` calibrated at `thr=0.9999` achieves `100%` recall (`22/22` GTs, `R50=0.500`), but `1` top-ranked `1.0000` FP on `O6` ties with TPs and clips `O6`'s `5`-image FROC at `≤0.425` FP (`≤2` FPs) to `0.3182`; `mr23_arm_c_pseudo` has better upper-tail calibration (`thr=0.9787`) and achieves `0.9091` `O6 FROC25@0.425`.*

---

## 5. Controlled Ablations: View Count (`N`), Aperture (`R`), Pose Correction & Box Projection

### 5.1 View-Count Scaling (`N ∈ {4, 8, 16, 32}` at `R=3.5`) & Diminishing Returns
- **`dino_unet_pseudo_16c7` (`E_proj_wbf`):** `FROC25@0.425` rises `0.8229 (N=1) → 0.9062 (N=4, 105 ms) → 0.9271 (N=8, 210 ms) → 0.9375 (N=16, 421 ms) → 0.9427 (N=32, 843 ms)`. **Over 70% of the total `N=32` gain is already captured by `N=4–8`**, and `N=32` doubles latency for only `+0.52 pp` while increasing empty-scene FP (`0.5 → 1.1`).
- **`thermal_yolo11s` (`F_cons_strict`):** peaks at **`N=4` (`0.4688`, `112 ms`, empty FP `0.6`)**, then degrades at `N=32` (`0.3906`, `900 ms`, empty FP `8.8`) as redundant views accumulate correlated clutter.
- **`thermal_lora_full_mvr` (`E_proj_wbf`) & `thermal_frozen_full_mvr` (`F_cons_strict`):** both peak at **`N=4`** (`0.3594` and `0.3177`, `~680 ms/vp`, `0.0` empty FP) because higher `N` scales Full-MVR latency linearly to `5.5 s/vp` with no FROC gain.

### 5.2 Decoupled Aperture Radius (`R ∈ {2.0, 3.5, 5.5}` at Fixed `N=16`)
- **`dino_unet_pseudo_16c7`:**
  - `E_proj_wbf`: `R=2.0 → 3.5 → 5.5` drives `FROC25@0.425` **`0.8958 → 0.9375 → 0.9792`**, `AP25` **`0.9178 → 0.9587 → 0.9878`**, and slashes empty-scene FP **`3.5 → 0.5 → 0.0`**.
  - `F_cons_rescue`: `R=2.0 → 3.5 → 5.5` drives `FROC25@0.425` **`0.6823 → 0.9427 → 0.9948`**, `net_rec25` **`-43 → +7 → +17`**.
- **Physical explanation:** Narrow baselines (`R=2.0`) leave `N=16` views tightly packed over the same canopy gaps and hot ground patches, causing background FPs to corroborate each other; wide baselines (`R=5.5`) maximize parallax between canopy clutter and the ground SFP, breaking false-positive consensus while keeping true people aligned.

### 5.3 Original vs. MR-18C Pose-Corrected Extrinsics & `corners` vs. `center_scale` (`N=16, R=3.5`)

| Model | Method | Orig `center_scale` (`FROC25 / AP25 / AP50 / ctr`) | Pose-Corr `center_scale` (`FROC25 / AP25 / AP50 / ctr`) | Orig `corners` (`FROC25 / AP25 / AP50`) |
|---|---|---|---|---|
| `dino_unet_pseudo_16c7` | `E_proj_wbf` | `0.9375 / 0.9587 / 0.3280 / 2.45 px` | `0.9323 / 0.9538 / 0.2523 / 3.01 px` | `0.9375 / 0.9588 /` **`0.4881`** |
| `dino_unet_pseudo_16c7` | `F_cons_rescue` | `0.9427 / 0.9596 / 0.3416 / 2.45 px` | `0.9375 / 0.9511 / 0.2688 / 3.01 px` | `0.9427 / 0.9597 /` **`0.4860`** |
| `mr23_arm_c_pseudo` | `E_proj_wbf` | `0.9479 / 0.9578 / 0.2914 / 2.62 px` | `0.9479 / 0.9507 / 0.2392 / 3.05 px` | `0.9479 / 0.9579 /` **`0.4022`** |
| `thermal_yolo11s` | `F_cons_rescue` | `0.4531 / 0.6477 / 0.4603 / 3.13 px` | `0.4531 / 0.6587 / 0.4490 / 3.83 px` | `0.4531 / 0.6460 /` **`0.4957`** |
| `thermal_lora_full_mvr` | `E_proj_wbf` | `0.1719 / 0.6608 /` **`0.3636`** `/ 6.94 px` | `0.1771 / 0.6709 / 0.3176 / 6.88 px` | `0.1719 / 0.6642 / 0.3270` |
| `thermal_frozen_full_mvr` | `G_vis_geom` | `0.2344 / 0.6619 /` **`0.2895`** `/ 4.00 px` | `0.2396 / 0.6624 / 0.2548 / 4.63 px` | `0.2292 / 0.6421 / 0.2606` |

---

## 6. Direct Answers to All Eight Research Questions (Section 9)

1. **Can detection-level fusion outperform the strongest single-view detector?**  
   **Yes — decisively across all 6 detectors (`6/6`).** On the strongest single-view detector (`dino_unet_pseudo_16c7`), detection-level fusion raises pooled `FROC25@0.425` from `0.8229 → 0.9948` (`+17.2 pp`), `AP25` from `0.8616 → 0.9878` (`+12.6 pp`), and strict `6-fold LOSO R25` from `0.8352 → 0.9750` (`+14.0 pp`) at lower FP/image (`0.333` vs. `0.367`).
2. **Can it outperform pose-corrected integral-image detection?**  
   **Yes — on all 6 detectors in `6-fold LOSO R25` and on `5/6` in pooled `FROC25@0.425`, while running `1.87×–7.0×` faster than `C2` (`785 ms/vp`).** On `dino_unet_pseudo_16c7`, `F_cons_rescue_N16_R55` beats `C2_integral_posecorr_N96` by `+10.9 pp` pooled `FROC25@0.425` (`0.9948` vs. `0.8854`) and `+8.9 pp` `6-fold LOSO R25` (`0.9750` vs. `0.8862`); on `mr23_arm_c_pseudo`, by `+17.7 pp` pooled `FROC25@0.425` (`0.9740` vs. `0.7969`); and on `thermal_yolo11s`, by `+41.2 pp` pooled `FROC25@0.425` (`0.4688` vs. `0.0573`) because native views avoid integral blur collapse.
3. **Can different views recover people missed in the reference image?**  
   **Yes — verified quantitatively.** On `dino_unet_pseudo_16c7`, `F_cons_rescue_N16_R55` recovers **`+18` reference-frame GTs missed by `A_single_ref` while losing only `1`** (`net +17`, reaching `191/192` GTs). On `thermal_yolo11s`, `F_cons_strict_N4_R35` recovers **`+35 / -12` (`net +23`)**; on `thermal_lora_full_mvr`, `G_vis_geom_N16_R35` recovers **`+75 / -5` (`net +70`)**. *(Again, these are viewpoint-level GT annotations across 40 viewpoints, not distinct physical individuals.)*
4. **Does multi-view consensus suppress background false positives?**  
   **Yes — dramatically when baseline diversity is sufficient (`R ≥ 3.5–5.5`).** On empty scenes `F8/F10`, `dino_unet_pseudo_16c7` drops from `7.2 FP/img` (`A_single_ref`) and `72.4 FP/img` (`D_proj_nms N=32`) to **`0.0 FP/img` (`E_proj_wbf_N16_R55`)** and **`0.3 FP/img` (`F_cons_rescue_N16_R55`)** — a **96–100% reduction**. On `mr23_arm_c_pseudo`, empty FP drops `3.8 → 0.0–0.2`; on `thermal_yolo11s`, `1.8 → 0.6`; on `Frozen/LoRA Full-MVR`, `0.1–0.3 → 0.0`.
5. **Does consensus incorrectly remove heavily occluded people visible in only one view?**  
   **Yes in principle (confirmed in synthetic validation), with an important trade-off on real AOS.** In synthetic `accurate_h0`, `F_cons_strict` removes single-gap target `#6` `100%` of the time (`survival = 0.0`), while `F_cons_rescue` recovers it `100%` (`survival = 1.0`, `FP = 0.0`). On real sparse-view AOS (`N=4`), high-confidence rescue (`0.995`) admits uncorroborated single-view FPs and lowers `FROC25@0.425` (`dino_unet_pseudo 0.854 → 0.740`, `yolo 0.469 → 0.307`), whereas at wider `N=16, R=5.5`, `F_cons_rescue` achieves the #1 overall result (`0.9948`). Rescue should therefore only be enabled when single-view upper-tail precision is well-calibrated (or paired with wide-aperture `N ≥ 8–16`).
6. **Does geometric pose correction improve detection association?**  
   **No — MR-18C radiometric GLV pose correction (`kurmi_3dof`) does NOT help detection-level association on real AOS.** Across `16/18` tested pairs (`N=16, R=3.5`), GLV-corrected poses slightly increased `center_err25` (`+0.4–0.8 px`), reduced `AP50` (`-2` to `-8 pp`), and added `729 ms/vp` overhead. Original COLMAP extrinsics are faster and geometrically cleaner for box projection because GLV optimizes global thermal contrast rather than metric 3D camera geometry.
7. **Which detector benefits most from multi-view evidence?**  
   - **Highest absolute SAR performance:** **`DinoUNetInspired` Thermal Pseudo-Mask (`16C.7`)** (`6-fold LOSO R25 = 0.9750 @ FP 0.333`, pooled `FROC25@0.425 = 0.9948`) and **`MR-23 Arm C`** (`LOSO R25 = 0.9633`, pooled `FROC25 = 0.9740`, `O6 FROC25 = 0.9091`) — fast (`~25 ms/view`) and strongly synergistic with wide-aperture consensus.
   - **Largest relative rescue vs. integral AOS:** **`Thermal YOLO11s`** (`+41.2 pp` pooled `FROC25` vs. `C1`, `+36.1 pp` `LOSO R25` vs. `C1`) because detection-level fusion completely bypasses integral-blur failure.
   - **Largest relative gain over single-view (`A`):** **`MR-23 Arm C`** (`+36.5 pp` pooled `FROC25`, `+34.7 pp` `LOSO R25`) and **`Thermal LoRA Full-MVR`** (`+25.5 pp` pooled `FROC25`, `+26.3 pp` `LOSO R25`).
8. **How much computation is required for each additional recovered person?**  
   Total detection-level latency scales as `N × det_ms + fusion_ms` (`fusion_ms ≈ 1–15 ms` after vectorization):
   - **`dino_unet_pseudo_16c7`:** `F_cons_rescue_N16_R55` costs **`420.4 ms/vp`** (`16 × 25.8 ms`, `1.87×` faster than `C2`'s `785 ms`) = **`989 ms` per net recovered reference-frame TP** across `40` viewpoints (`40 × 420.4 ms / 17`), while `E_proj_wbf_N8_R35` delivers `FROC25 = 0.9271` at only **`210.1 ms/vp`** (`1,401 ms/net TP`).
   - **`thermal_yolo11s`:** `F_cons_strict_N4_R35` costs just **`111.9 ms/vp`** = **`194.7 ms` per net recovered TP** (`40 × 111.9 / 23`), making `N=4` YOLO consensus the lowest-cost multi-view rescue.
   - **`Frozen/LoRA Full-MVR` (`~166 ms/view`):** `N=4` costs `~680 ms/vp`, while `N=16–32` reaches `2.7–5.6 s/vp` (`1,885–3,075 ms/net TP`), motivating `N=4–8` (or CUDA batching) for ViT-672 backbones.

---

## 7. Limitations, Visualizations & Reproducibility

### Remaining Limitations
1. **Open-canopy winter flights (`O1–O6`):** Non-test `TRAIN+VALID` flights have sparser winter canopy than locked dense-foliage `TEST` flights; gains on `O1–O6` should not be assumed verbatim on dense summer vegetation until authorized `TEST` evaluation or multi-view dense-canopy validation.
2. **Planar SFP assumption & off-plane parallax:** Missing DEMs and 3D target coordinates limit projection to a single focal plane (`~21 px` shift at `h=1.5 m` in synthetic tests), capping strict `AP75` near zero even when `AP25` approaches `0.99`.
3. **Upper-tail confidence saturation on `dino_unet_pseudo_16c7`:** `p90` mask probabilities cluster at `0.999–1.000`, complicating cross-scene threshold transfer on `VALID/O6` (`thr=0.9999`); logit-space / temperature-scaled calibration is a clean future refinement (note `mr23_arm_c_pseudo`'s `mean` aggregation already transferred much more cleanly to `O6`).
4. **No online real-time streaming tracker:** MR-25 evaluates frame-synchronized static multi-view batches; real UAV deployment would amortize per-frame inference across a sliding window so marginal cost per new frame is `1× det_ms + ~3 ms` fusion rather than `N× det_ms`.

### Local Programmatic Visualizations (`8` PNGs under `<LOGXY_OUTPUT_ROOT>/mr25_geometric_multiview_detection/visualizations/`)
1. `01_synthetic_geometry_and_single_gap_ablation.png`
2. `02_methods_A_to_G_sar_comparison.png`
3. `03_recall_and_fp_vs_view_count_N.png`
4. `04_froc25_and_froc50_curves.png`
5. `05_pose_correction_and_box_proj_ablation.png`
6. `06_performance_vs_inference_cost.png`
7. `07_qualitative_multiview_projection_and_fusion.png`
8. `08_qualitative_failure_cases_and_empty_fp.png`

### Exact Reproduction Commands
```bash
# 1. Unit tests (projection round-trip, homography, independence weights, consensus rescue, synthetic suite, TEST split guard)
PYTHONPATH=src pytest tests/test_mr25_multiview_fusion.py tests/test_sar_evaluation_metrics.py -q

# 2. Full MR-25 benchmark (reuses local archives, checkpoints & caches; mandatory online W&B)
python scripts/run_mr25_geometric_multiview_detection.py \
  --artifact-root "$LOGXY_ARTIFACTS_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr25_geometric_multiview_detection" \
  --yolo-python "$LOGXY_YOLO_PYTHON" \
  --workbook-in "$LOGXY_OUTPUT_ROOT/mr24_historical_sar_reevaluation/LogXY_Benchmark_20261212_mr24.xlsx" \
  --device auto \
  --wandb-mode online
```

---

## 8. Tracking & Milestone Provenance
- **Online W&B run:** [`2buwj9cj`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2buwj9cj) (`414.1 s` total with cached predictions; `4` aggregate tables + summary metrics; zero raw images, annotations, checkpoints, or raw predictions uploaded).
- **Milestones:** Milestone 1 (`fa6711a`: `mr25_multiview_fusion.py` + `test_mr25_multiview_fusion.py`), Milestone 2 (`2cf4b19`: `run_mr25_geometric_multiview_detection.py`), Milestone 3 (vectorized bit-exact fusion + cached evaluation fixes + verified report, 5 sanitized benchmark files, registry, roadmap, `PROGRESS.md`, and HPC docs).
- **Stop boundary respected:** Stopped cleanly after the bounded MR-25 pilot; no vision-reasoning occlusion removal (`MR-19`), IAOS/trACT temporal tracking (`MR-20`), full WiSARD downloads, protected `TEST` access, or new model training were initiated.
