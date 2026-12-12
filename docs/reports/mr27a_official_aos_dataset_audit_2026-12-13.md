# MR-27A — Comprehensive Official AOS Dataset Audit & MR-07 / MR-28 Preparation

**Date:** 2026-12-13
**Work Item:** `MR-27A` (Official AOS Dataset Comprehensive Audit)
**W&B Run (Online, Aggregate-Only):** [`230htgy0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/230htgy0) (`mr27a_official_aos_audit_20261213`, group `mr27a_official_aos_dataset_audit`)
**Cumulative Benchmark Workbook:** `LogXY_Benchmark_20261213_mr27a.xlsx` (**69 sheets**; preserved all 67 prior sheets from `LogXY_Benchmark_20261212_mr22.xlsx`, adding `MR27A_Official_AOS_Audit` and `MR27A_Multimodal_Readiness`)
**Scope & Guardrails:** Primary-source audit of all **13** official AOS Data resources listed in `JKU-ICG/AOS/AOS Data/README.md`, bounded geometric & cross-modal verification on already-local non-TEST AOS assets (`O1–O6` + empty `F8/F10`), and lightweight `6`-viewpoint fixed-checkpoint compatibility check. **Zero large downloads, zero retraining, zero protected `TEST` access (`F0–F7, F9, F11`, `test1376`, `test900` strictly hard-blocked), and full MR-07 / MR-28 experiments intentionally deferred until approval.**

---

## 1. Executive Summary & Headline Findings

1. **Primary-Source Verification of All 13 Official AOS Data Resources:** Every resource listed in `JKU-ICG/AOS/AOS Data/README.md` (`stable_release`) was audited directly against live Zenodo API records (`10210035`, `10450971`, `8423145`, `7867080`, `7472380`, `6966437`, `5680949`, `5013640`, `4349220`, `3894773`, `4024677`, `6382373`), Figshare API (`11836296`), official dataset `README.md` files, `arXiv:2402.06991`, and our local extracted archives.
2. **Major Discovery — Zero New Downloads Are Required for Both `MR-07` (RGB–Thermal Fusion) and `MR-28` (Simultaneous Multi-View + Multi-Modal Fusion):**
   - **Already-local `Zenodo 4024677` (`RAW_lowresRGB` + `YOLO.zip`)** contains **`3,089` calibrated 1:1 `512×512` Sony A6000 `RGB_rect` ↔ FLIR `thermal_rect_meanAdj` pairs** across all `8` non-TEST flights (`O1–O6` + empty `F8/F10`), sharing the **exact same COLMAP world coordinate frame** (`||C_rgb - C_th|| = 0.0000 m`, `std = 0.0000`) and **identical virtual pinhole intrinsics `K_rect`** (`fx = fy = 512 / 0.95 = 538.947`, `cx = cy = 256.0`, `50.815°` FoV from `_rectification/src/undistort.cpp`) with a constant rigid-rig rotation **`R_rel = 0.8896°`** (`std ≤ 0.00004°`).
   - Applying the exact depth-independent cross-modal homography $H_{\text{th}\to\text{rgb}} = K_{\text{rect}} R_{\text{rgb}} R_{\text{th}}^T K_{\text{rect}}^{-1}$ maps Sony RGB pixels directly onto FLIR thermal pixel coordinates (verified across all 4 sign conventions via smoothed interior Sobel edge-NCC on 16-bit thermal PNGs: `R_rgb @ R_th.T` consistently beats raw and opposite-sign transforms, reducing shift to `2.8–4.1 px` while opposite sign degrades to `8.6–12.1 px`; residual `~2–4 px` reflects the small unmodeled physical Sony–FLIR lever arm, i.e., `≤ 0.25` of a `16×16` DINOv3 patch and geometrically absorbed by `IoU ≥ 0.25` detection-level fusion).
   - Every non-TEST flight also contains **`COLMAP/points3D.txt` (`148,356–275,021` sparse 3D points per flight)** + `KML` GPS tracks, enabling sparse ground-vs-canopy height-span auditing (`z_span = 0.83–1.56` on open `O1–O6` vs `5.16–7.43` on dense forest `F8/F10`) without fabricating a dense LiDAR DEM or 3D person GT.
   - **Already-local `Zenodo 6382373` (`Integral Images`)** provides **`4,266 / 4,266` (`100.0%`)** exact filename-matched, **`100.0%` byte-identical `.txt` person-label** RGB integral (`SARAOS/AOS`) ↔ thermal integral (`SARAOS_thermal/AOS`) pairs across `TRAIN` (`3,726`: `O1–O5, F8, F10`) and `VALID` (`540`: `O6`), with **`3.162 px` median cross-modal edge shift** (`3.00–4.12 px`).
3. **Important Primary-Source Discrepancies & Negative Findings Across the Remaining 11 Official Datasets:**
   - **`#2 Reciprocal Visibility` (`arXiv:2402.06991`):** `JKU-ICG/AOS/AOS Data/README.md` contains a **broken duplicate URL** erroneously pointing to Zenodo `10210035` (*Image Fusion*), and the paper lists no public code or dataset archive.
   - **`#4 Stereoscopic Depth Estimation` (`Zenodo 8423145`, `2.37 GB`):** Official README explicitly reports that **computational stereo matching failed** through foliage; the release consists of a human psychophysics user study + 4 COLMAP `.ply` scenes with zero person bounding-box GT.
   - **`#9 Combined Person Classification` (`Zenodo 5013640`, `951 MB`):** Redundant for our local workspace because its `23` image pairs derive from the same `18` SARAOS flights already present in `4024677` and `6382373`.
   - **`#1 AOS Simulation 33k` (Google Drive) & `#6 AOS with Swarms` (`Zenodo 7472380`, `11.66 GB`):** Simulated-only; unnecessary to download locally for real-data MR-07/MR-28.
   - **`#10 Autonomous Person Classification` (`Zenodo 4349220`, `7.93 GB`):** Thermal-only 1D-aperture field flights (no RGB–thermal pairs); its small `__Camera_Calibration.zip` (`19.8 MB`) and `3_Adaptive_Search.zip` (`289 MB`) archives are logged as optional future references for **`MR-27B` (UAV Camera & AOS Integration)**.
   - **`#3 Image Fusion`, `#5 SAAI`, `#7 IAOS`, `#8 Camera Arrays`:** Already local and audited in `MR-08/17`, `MR-21`, `MR-20A`, and `MR-20B`; none contain calibrated RGB–thermal pairs with verified person boxes. **`#13 Nesting Observation` (`Figshare 11836296`, `2.06 GB`)** is inventory-only (bird-nest domain).
4. **Lightweight 6-Viewpoint Detector Compatibility Sanity Check (Critical Design Input for `MR-07` & `MR-28`):**
   - On raw single-view `512×512` `H`-warped RGB (`raw4024677_warped_RGB_rect_6vp`, `41` GTs), fixed source-locked RGB detectors suffer severe nadir camouflage-net/canopy domain shift (`R25@src = 0.000–0.024`, candidate ceiling `0.049–0.146`), whereas on **AOS integral RGB (`integral6382373_RGB_6vp`, `42` GTs)**, optical occlusion removal dramatically restores RGB DINOv3 sensitivity (`rgb_lora_full_mvr` candidate ceiling **`0.146 → 0.667` [4.6×]**, `R25@src 0.000 → 0.214 @ 0.83 FP/img`; `rgb_frozen_full_mvr` **`0.122 → 0.571` [4.7×]**; `rgb_yolo11s` `0.049 → 0.286` [5.8×]).
   - Meanwhile, on the exact same `6` thermal viewpoints, `dino_unet_pseudo_16c7` already achieves `R25@src = 0.9512` (`39/41`) on both single and integral thermal frames (`FP/img = 1.83 / 1.50` before MR-25 calibration).
   - **Implication:** Naive equal-weight single-view RGB+Thermal fusion would degrade thermal precision via noisy RGB single-view clutter; **`MR-07` and `MR-28` MUST test asymmetric confidence-weighted / visibility-aware fusion and AOS integral / multi-view RGB representations alongside thermal MR-25.**
5. **FCOS Full-MVR vs. Dino U-Net Identical-Condition Comparability:**
   - **Symmetric RGB + Thermal** comparisons under identical scenes, annotations, view subsets, and atomic LOSO calibration are directly feasible without retraining for **`YOLO11s`**, **`Frozen Full-MVR FCOS`**, and **`LoRA Full-MVR FCOS`**.
   - **No trained RGB `DinoUNetInspired` checkpoint exists** in the repository (only thermal `dino_unet_pseudo_16c7`, `dino_unet_box_16c7`, and `mr23_arm_c_pseudo` exist). Therefore, `DinoUNetInspired` participates in `MR-07` / `MR-28` via **best-per-modality heterogeneous fusion** (`Thermal DinoUNet Pseudo 16C.7` + `RGB YOLO11s / Frozen-LoRA Full-MVR`) evaluated under identical matched splits, labels, and FP budgets—never falsely presented as a symmetric RGB+Thermal `DinoUNetInspired` model without new training (which is outside active scope).

---

## 2. Complete Inventory of All 13 Official AOS Data Resources

Machine-readable tables:
- [`docs/benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_official_aos_dataset_audit.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_official_aos_dataset_audit.csv)
- [`docs/benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_dataset_metadata_inventory.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_dataset_metadata_inventory.csv)
- [`docs/benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_source_inventory.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_source_inventory.csv)

| # | Official Resource | Host / ID | Size | Modalities | Raw vs. Integral | Calib / Poses / 3D | Person GT | Local Status | Role for MR-07 / MR-28 / MR-27B |
|---:|---|---|---:|---|---|---|---|---|---|
| 1 | AOS Simulation (33k scenes) | GDrive (`tensorware/aos-simulation`) | ~50+ GB | Sim RGB (+mask/depth in WebGL) | Integral + sim views | Synthetic pinhole | Sim person/scene | Not downloaded (audited MR-22) | Deferred sim-only reference |
| 2 | Reciprocal Visibility | Broken link in README (`10210035`); `arXiv:2402.06991` | N/A | Paper-only sim/real | N/A | No public files | None | Unavailable | Blocked — broken link & no public release |
| 3 | Image Fusion (Single + Integral) | Zenodo `10210035` + `10450971` | 26.7 MB | 6 demo RGB+T / multispectral | Single + Integral | Pre-aligned demos only | None | **Local (MR-08/17)** | Method reference only (no GT) |
| 4 | Stereoscopic Depth Estimation | Zenodo `8423145` | 2.37 GB | RGB stereo + 4 COLMAP `.ply` | Integral stereo pairs | 4 `.ply` clouds; stereo failed | None (user study) | Not downloaded | Not suitable for MR-07/28 (stereo failed) |
| 5 | Synthetic Aperture Anomaly Imaging | Zenodo `7867080` | 123.3 MB | Simulated RGB only | 6 sim scenarios | None | None | **Local (MR-21)** | Completed in MR-21; no thermal/GT |
| 6 | AOS with Swarms | Zenodo `7472380` | 11.66 GB | Sim RGB/Thermal swarm | Multi-drone sim | Sim trajectories | Sim targets | Not downloaded | Too large locally; sim-only |
| 7 | Inverse AOS (IAOS) | Zenodo `6966437` | 79.2 MB | Thermal only (`166` PNGs) | Static cam temporal | None | None | **Local (MR-20A)** | Completed in MR-20A; no RGB/GT |
| 8 | AOS Camera Arrays (Tracking) | Zenodo `5680949` | 360.6 MB | RGB only (`20` 10-cam sets) | 10-cam + Integral | None | None | **Local (MR-20B)** | Completed in MR-20B; no thermal/GT |
| 9 | Combined Person Classification | Zenodo `5013640` | 951 MB | RGB + Thermal (`23` pairs) | Derived from SARAOS | Subset of `4024677` | SARAOS labels | Not downloaded | Redundant w/ local `4024677` & `6382373` |
| 10 | Autonomous Person Classification | Zenodo `4349220` | 7.93 GB | Thermal only (1D aperture) | Live UAV flights | `__Camera_Calibration.zip` (`19.8 MB`) | Flight detections | Not downloaded | Optional **`MR-27B`** UAV hardware reference |
| 11 | **Person Classification with AOS (SARAOS Raw + YOLO)** | **Zenodo `4024677`** | **~16 GB local** | **Calibrated RGB + Thermal (`3,089` non-TEST pairs)** | **Raw `RGB_rect` + `thermal_rect_meanAdj` + `YOLO.zip`** | **Shared COLMAP poses (`0.000 m`, `0.890°`), `K_rect`, `points3D.txt`, KML** | **`40` ref vps / `192` confirmed person boxes (`TRAIN+VALID`); `TEST` locked** | **ALREADY LOCAL** | **PRIMARY for `MR-07` (Single RGB+T) & `MR-28` (MV+MM Pipelines A–F)** |
| 12 | **RGB and Thermal Integral Images** | **Zenodo `6382373`** | **~4.2 GB local** | **Paired RGB + Thermal (`4,266` non-TEST pairs)** | **Pre-rendered `512×512` AOS Integrals** | **Filename-encoded `fpH/rx/ry/rot/conAHE`; `3.16 px` shift** | **`100%` byte-identical `.txt` person boxes (`TRAIN+VALID`); `TEST` locked** | **ALREADY LOCAL** | **PRIMARY for `MR-07` (Integral RGB+T across optical settings)** |
| 13 | Nesting Observation | Figshare `11836296` | 2.06 GB | Wildlife RGB/T | Field bird nests | N/A | Bird nests only | Inventory only | Out of domain (non-human) |

---

## 3. Bounded Geometric & Cross-Modal Verification (Non-TEST Assets Only)

All checks enforced `assert_mr27a_split_allowed(split, scene)` so protected `TEST` flights (`F0–F7, F9, F11`) were **never opened or read**.

### 3.1 `Zenodo 4024677` (`RAW_lowresRGB`) Rigid-Rig & `Zenodo 6382373` Paired Integral Verification

Source tables: [`mr27a_rgb_thermal_pairing_audit.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_rgb_thermal_pairing_audit.csv) and [`mr27a_multiview_multimodal_feasibility.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_multiview_multimodal_feasibility.csv).

| Split | Scene | Empty? | `4024677` 1:1 RGB↔T Frames | Rig Offset (m) | Rig `R_rel` (deg ± std) | Ref VPs / Person GTs | `COLMAP points3D` (`z_span`) | `6382373` Paired Integrals (`100%` `.txt` match) | `6382373` Edge Shift (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TRAIN` | `O1` | No | `373 / 373` | `0.0000` | `0.8896 ± 0.00003` | `5 / 49` | `266,003` (`1.30`) | `540 / 540` | `3.00` |
| `TRAIN` | `O2` | No | `368 / 368` | `0.0000` | `0.8896 ± 0.00002` | `5 / 50` | `234,004` (`1.40`) | `540 / 540` | `3.16` |
| `TRAIN` | `O3` | No | `416 / 416` | `0.0000` | `0.8896 ± 0.00000` | `5 / 22` | `275,021` (`1.56`) | `540 / 540` | `3.00` |
| `TRAIN` | `O4` | No | `382 / 382` | `0.0000` | `0.8896 ± 0.00000` | `5 / 29` | `250,330` (`1.34`) | `540 / 540` | `3.00` |
| `TRAIN` | `O5` | No | `406 / 406` | `0.0000` | `0.8896 ± 0.00000` | `5 / 20` | `233,365` (`0.83`) | `540 / 540` | `3.16` |
| `TRAIN` | `F8` | Yes | `358 / 358` | `0.0000` | `0.8896 ± 0.00002` | `5 / 0` | `148,356` (`5.16`) | `486 / 486` | `4.00` |
| `TRAIN` | `F10` | Yes | `399 / 399` | `0.0000` | `0.8896 ± 0.00004` | `5 / 0` | `266,536` (`7.43`) | `540 / 540` | `3.16` |
| `VALID` | `O6` | No | `387 / 387` | `0.0000` | `0.8896 ± 0.00001` | `5 / 22` | `229,643` (`0.95`) | `540 / 540` | `4.12` |
| **Total** | **8 non-TEST** | **2 empty** | **`3,089` exact pairs** | **`0.0000 m`** | **`0.8896°` constant** | **`40` vps / `192` GTs** | **`1.95M` 3D pts** | **`4,266 / 4,266` (`100%`)** | **`3.16 px` med** |

**Exact Cross-Modal Sign & Residual Verification:**
- On all `40` verified reference viewpoints, whitened FFT edge-phase correlation measured **`4.243 px` median BEFORE $H$ → `4.000 px` median AFTER $H$**.
- Independent interior spatial smoothed-Sobel edge-NCC across 16-bit normalized thermal PNGs (`O1, O3, O6, F8`) confirmed **$H_{\text{th}\to\text{rgb}} = K_{\text{rect}} R_{\text{rgb}} R_{\text{th}}^T K_{\text{rect}}^{-1}$ is the unique correct rotation sign**: `R_rgb @ R_th.T` reduced residual shift to `2.83–4.12 px` and achieved the highest edge-NCC on every scene (`O1: 0.1598→0.1841`, `O3: 0.2924→0.2946`, `O6: 0.4285→0.4291`, `F8: 0.4462→0.4577`), whereas the inverse sign `R_th @ R_rgb.T` doubled/tripled error to `8.60–12.08 px` and dropped NCC.
- Visual overlay verification (`02_raw_lowres_rgb_thermal_rigid_rig_alignment.png`) confirms that thermal GT boxes land directly on every lying person under the camouflage nets in `O1`, `O3`, and `O6`. The `~2–4 px` residual matches a small unmodeled physical Sony–FLIR lens lever arm (modeled as `0.0000 m` in COLMAP) and is **geometrically negligible for detection-level fusion (`IoU ≥ 0.25`)**.

### 3.2 Resolved vs. Remaining Geometry Blockers

Full audit: [`mr27a_geometry_depth_visibility_audit.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_geometry_depth_visibility_audit.csv).

- **Resolved for `MR-07` & `MR-28`:**
  1. Exact 1:1 calibrated RGB–thermal camera correspondence (`3,089` non-TEST pairs in `4024677`).
  2. Shared COLMAP world frame + identical virtual pinhole `K_rect` (`512×512`, `f_factor = 0.95`) enabling exact cross-modal homography AND exact planar SFP multi-view projection in **both** RGB and Thermal.
  3. Sparse `COLMAP/points3D.txt` per flight giving quantitative scene height span (`z_span`) distinguishing open fields (`O1–O6`) from tall forest canopy (`F8/F10`).
  4. `4,266` verified 1:1 RGB–thermal integral pairs (`6382373`) with `100%` identical `.txt` labels.
- **Still Unresolved (Explicitly Preserved — Never Fabricated):**
  1. Dense LiDAR DEMs and official 3D ground-truth person contours remain absent for the 17 non-`F0` flights (`F0` is protected `TEST`).
  2. Physical Sony–FLIR lever-arm baseline is absorbed into `0.000 m` COLMAP centers, leaving `~2–4 px` finite-depth parallax (tolerable for late/detection-level fusion; must be noted for pixel-level fusion).
  3. `O1–O6` are open-canopy winter camouflage-net flights (not dense leafy summer forest like locked `TEST`), so all `MR-07`/`MR-28` conclusions on `O1–O6 + F8/F10` must state this canopy caveat explicitly.
  4. `WiSARD` Stage W0 remains `verified_paired_unregistered` (`~0.45`-frame motion sync jitter, `0/6` label-free methods pass `8/16 px` gate), so `AOS 4024677` + `6382373` supersede WiSARD as our immediate verified multimodal benchmarks.

---

## 4. Lightweight 6-Viewpoint Detector Compatibility Sanity Check (Not Full MR-07/MR-28)

Fixed SHA-256-verified checkpoints evaluated on `1` reference viewpoint per positive scene (`O1–O6`, `6` images total, `41` raw GTs / `42` integral GTs; zero retraining, zero target calibration). Full table: [`mr27a_lightweight_compatibility_check.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_lightweight_compatibility_check.csv).

| Representation | Modality | Model (Fixed SHA-256) | Source Thr | `R25@src` | `FP25/img@src` | `R25` Candidate Ceiling | Latency (ms/img) |
|---|---|---|---:|---:|---:|---:|---:|
| `raw4024677_warped_RGB_rect_6vp` | RGB | `rgb_yolo11s_train5000` (`cf30fae2`) | `0.04` | `0.0244` | `5.500` | `0.0488` | `167.8` |
| `integral6382373_RGB_6vp` | RGB | `rgb_yolo11s_train5000` (`cf30fae2`) | `0.04` | `0.1667` | `3.333` | `0.2857` | `143.0` |
| `raw4024677_warped_RGB_rect_6vp` | RGB | `rgb_frozen_full_mvr` (`6843d1d5`) | `0.59` | `0.0000` | `0.500` | `0.1220` | `206.7` |
| `integral6382373_RGB_6vp` | RGB | `rgb_frozen_full_mvr` (`6843d1d5`) | `0.59` | `0.1429` | `0.667` | **`0.5714`** | `176.2` |
| `raw4024677_warped_RGB_rect_6vp` | RGB | `rgb_lora_full_mvr` (`67cca34f`) | `0.59` | `0.0000` | `1.000` | `0.1463` | `171.9` |
| `integral6382373_RGB_6vp` | RGB | `rgb_lora_full_mvr` (`67cca34f`) | `0.59` | **`0.2143`** | `0.833` | **`0.6667`** | `170.4` |
| `raw4024677_thermal_single_6vp` | Thermal | `dino_unet_pseudo_16c7` (`2fede9b9`) | `0.99` | **`0.9512`** | `1.833` | **`0.9512`** | `25.8` |
| `raw4024677_thermal_integral_6vp` | Thermal | `dino_unet_pseudo_16c7` (`2fede9b9`) | `0.99` | **`0.9512`** | `1.500` | **`0.9512`** | `25.8` |
| `raw4024677_thermal_single_6vp` | Thermal | `thermal_frozen_full_mvr` (`62f8b895`) | `0.61` | `0.2439` | `1.000` | `0.7317` | `165.1` |
| `raw4024677_thermal_integral_6vp` | Thermal | `thermal_frozen_full_mvr` (`62f8b895`) | `0.61` | `0.1951` | `0.667` | `0.8293` | `165.1` |
| `raw4024677_thermal_single_6vp` | Thermal | `thermal_lora_full_mvr` (`1c9b9d14`) | `0.58` | `0.2439` | `1.333` | `0.8049` | `167.7` |
| `raw4024677_thermal_integral_6vp` | Thermal | `thermal_lora_full_mvr` (`1c9b9d14`) | `0.58` | `0.2927` | `1.500` | `0.8049` | `167.7` |
| `raw4024677_thermal_single_6vp` | Thermal | `thermal_yolo11s` (`92258ecd`) | `0.02` | `0.3171` | `4.167` | `0.6098` | `27.3` |
| `raw4024677_thermal_integral_6vp` | Thermal | `thermal_yolo11s` (`92258ecd`) | `0.02` | `0.0488` | `2.333` | `0.2683` | `27.3` |

**Takeaways for `MR-07` & `MR-28`:**
1. **Optical occlusion removal (`6382373` Integral RGB) unlocks fixed RGB DINOv3 models:** `rgb_lora_full_mvr` candidate recall jumps `4.6×` (`0.146 → 0.667`) and `rgb_frozen_full_mvr` jumps `4.7×` (`0.122 → 0.571`) at low FP (`0.67–0.83/img`), meaning **target LOSO calibration + multimodal fusion on integral/multi-view RGB has genuine complementary signal**!
2. **Raw single-view RGB is heavily camouflage-occluded:** equal-weight single-view RGB+T fusion will likely fail or degrade thermal-only unless fusion is **asymmetric / confidence-weighted / modality-selective** (preserving high-confidence thermal detections while using RGB to suppress thermal false positives or rescue thermal misses).
3. **FCOS Full-MVR vs. Dino U-Net Identical-Condition Answer:**
   - **Symmetric RGB + Thermal (same architecture family on both modalities):** directly comparable across **`Frozen Full-MVR FCOS`**, **`LoRA Full-MVR FCOS`**, and **`YOLO11s`**.
   - **Heterogeneous Best-Per-Modality:** **`Thermal DinoUNet Pseudo (16C.7)`** (and `MR-23 Arm C`) paired with **`RGB LoRA/Frozen Full-MVR`** or **`RGB YOLO11s`**, evaluated on the exact same `40` viewpoints / `4,266` integral pairs, identical `6-fold LOSO` splits, and identical `<= 0.30 / <= 0.425` FP budgets.
   - **Symmetric RGB + Thermal `DinoUNetInspired`:** **NOT available** without training an RGB `DinoUNetInspired` checkpoint (outside current active scope).

---

## 5. Recommended `MR-07` & `MR-28` Experimental Designs

Machine-readable plan: [`mr27a_candidate_experiment_plan.csv`](../benchmarks/mr27a_official_aos_dataset_audit_20261213/mr27a_candidate_experiment_plan.csv).

### 5.1 `MR-07` — Multi-Modal RGB–Thermal Fusion (Mandatory Next Step)
- **Datasets (Already Local, Non-TEST Only):**
  - **Track 7A (Integral RGB+T):** `Zenodo 6382373` `TRAIN+VALID` (`432`-image balanced Slice A optical factorial across `O1–O6` + empty `F8/F10`, exact `100%` identical GT, zero new downloads).
  - **Track 7B (Calibrated Single-View RGB+T):** `Zenodo 4024677` `RAW_lowresRGB` `40` verified reference viewpoints (`192` GTs + empty `F8/F10`) using exact `H_{th->rgb}`-warped RGB paired with thermal.
- **Fixed Models (Zero Retraining):** Symmetric pairs (`Frozen Full-MVR`, `LoRA Full-MVR`, `YOLO11s`) + Best-per-modality heterogeneous pairs (`Thermal DinoUNet Pseudo 16C.7` + `RGB LoRA/Frozen MVR / YOLO11s`).
- **Fusion Methods:** (1) Single-modality RGB baseline, (2) Single-modality Thermal baseline, (3) Late detection-level WBF (`equal` vs `asymmetric thermal-prioritized` weights), (4) Cross-modal confirmation / FP suppression (boost or rescue only when secondary modality agrees or exceeds a high-confidence gate), (5) Visibility/contrast-aware modality gating (using label-free thermal contrast / `conAHE` indicators). *Early pixel-level and intermediate feature-level fusion remain strictly secondary/diagnostic due to frozen modality-specific heads and `~2–4 px` residual parallax.*
- **Evaluation & Gate:** Strict `6-fold LOSO` (`O1–O6` + empty `F8/F10`) using atomic calibration at `<= 0.30` and `<= 0.425` FP/image, full SAR suite (`AP25/50/75`, `R25/50`, `FROC25/50`, empty-scene FP, latency). **Pass gate:** fused pipeline must match or beat the strongest single modality on matched pairs without breaching empty-scene FP.

### 5.2 `MR-28` — Simultaneous Multi-View + Multi-Modal Fusion (Mandatory Following `MR-07`)
- **Dataset (Already Local, Non-TEST Only):** `Zenodo 4024677` `RAW_lowresRGB` (`3,089` calibrated RGB+T frames across `O1–O6, F8, F10`; `40` verified reference viewpoints, `192` GTs; `N=16, R=5.5` exact canonical MR-25 camera neighborhoods).
- **Controlled 6-Pipeline Comparison (`A–F`):**
  - **A.** Single-view RGB (`H`-warped to reference thermal frame)
  - **B.** Single-view Thermal
  - **C.** Multi-view RGB (exact MR-25 planar SFP projection + consensus on `N=16, R=5.5` RGB views, plus optional AOS RGB integral comparison)
  - **D.** Multi-view Thermal (**Exact Canonical MR-25** preserved bit-for-bit: FP32 prob maps, `center_scale`, `F_mv_consensus`, `baseline_length_scale=0.65`, atomic LOSO calibration)
  - **E.** Single-view RGB–Thermal Fusion (best method from `MR-07`)
  - **F.** **Simultaneous Multi-View + Multi-Modal Fusion:** (F1) late cross-modal fusion of MV-RGB (`C`) + MV-Thermal (`D`), (F2) joint multi-view multi-modal geometric consensus pool (weighting distinct camera viewpoints across both modalities), and (F3) thermal-anchored MR-25 with multi-view RGB FP veto / low-contrast rescue.
- **Fairness & Negative-Result Rule:** Identical `40` reference viewpoints, identical `N=16, R=5.5` camera sets, identical `6-fold LOSO` calibration, and strict comparison against `D` (`DinoUNet Pseudo` `0.9750 LOSO R25 / 0.9948 FROC25 / 0.000 empty FP`) so we honestly test whether adding multi-view RGB improves weaker detectors (`Frozen/LoRA/YOLO11s`) or trims remaining errors on `DinoUNet Pseudo` without inflating latency or empty-scene FP.

---

## 6. Visualizations, Tracking & Reproducibility

- **6 Local Visualizations** saved under `<LOGXY_DATA_ROOT>/outputs/mr27a_official_aos_audit/visualizations/`:
  1. `01_dataset_capability_matrix.png` — Capability heatmap across all 13 official AOS datasets.
  2. `02_raw_lowres_rgb_thermal_rigid_rig_alignment.png` — Raw vs. `H`-warped RGB + verified thermal GT overlay (`O1, O3, O6, F8`).
  3. `03_zenodo_6382373_integral_rgb_thermal_pairs.png` — Paired `6382373` RGB & Thermal integrals with identical GT boxes.
  4. `04_multiview_rgb_thermal_aperture_geometry.png` — Coincident Sony/FLIR camera trajectories & `COLMAP points3D` `z`-distributions (`O1, O6`).
  5. `05_cross_modal_shift_before_vs_after_homography.png` — Per-scene `40`-viewpoint cross-modal shift before vs. after $H_{\text{th}\to\text{rgb}}$ alongside `6382373` integral shift.
  6. `06_lightweight_rgb_thermal_detector_compatibility.png` — `6`-viewpoint fixed-checkpoint recall vs. candidate ceiling sanity check (`Raw RGB` vs. `Integral RGB` vs. `Thermal`).
- **Online W&B Run:** [`230htgy0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/230htgy0) (aggregate metrics, `mr27a_rgb_thermal_pairing` & `mr27a_lightweight_compatibility` tables, and native bar charts; zero raw images/predictions uploaded).
- **Reproduction Command (Portable, Zero Personal Paths):**
  ```bash
  PYTHONPATH=src python scripts/run_mr27a_official_aos_audit.py \
    --data-root "$LOGXY_DATA_ROOT" \
    --device auto \
    --wandb-mode online \
    --wandb-group mr27a_official_aos_dataset_audit \
    --wandb-run-name mr27a_official_aos_audit_20261213 \
    --tracking-phase mr27a_official_aos_dataset_audit \
    --tracking-local-root "$LOGXY_OUTPUT_ROOT/experiment_tracking"
  ```
- **Regression Tests:** `tests/test_mr27a_aos_dataset_audit.py` verifies `TEST` split hard-blocking (`F0–F7/F9/F11`, `test1376`, `test900`), exact rotational homography round-trip recovery (`0.00 px` on synthetic `0.89°` rigid rig), and completeness of all 13 official dataset audit records.
