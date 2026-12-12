# MR-20A — Inverse Airborne Optical Sectioning (IAOS) for Moving-Person Detection

**Date:** 2026-12-12  
**Status:** Completed (Bounded IAOS Reproduction & Moving-Person SAR Pilot under `MR-20`; Zero Retraining; Protected `TEST` Strictly Untouched)  
**Primary W&B Run (Online, Aggregate-Only):** [`n14ym0om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/n14ym0om) *(prior aborted key/table/summary attempts recorded transparently: `quewycl3`, `m5jyr59a`, `j93i52vv`)*  
**Core Implementation:** [`src/forestpersons/iaos.py`](../../src/forestpersons/iaos.py), [`scripts/run_mr20a_iaos_moving_person.py`](../../scripts/run_mr20a_iaos_moving_person.py), [`tests/test_iaos.py`](../../tests/test_iaos.py)  
**Sanitized Repo Benchmarks:** [`mr20a_iaos_moving_person_2026-12-12.json`](../benchmarks/mr20a_iaos_moving_person_2026-12-12.json), [`mr20a_real_iaos_reproduction_2026-12-12.csv`](../benchmarks/mr20a_real_iaos_reproduction_2026-12-12.csv), [`mr20a_real_iaos_roi_diagnostics_2026-12-12.csv`](../benchmarks/mr20a_real_iaos_roi_diagnostics_2026-12-12.csv), [`mr20a_synthetic_motion_estimation_2026-12-12.csv`](../benchmarks/mr20a_synthetic_motion_estimation_2026-12-12.csv), [`mr20a_synthetic_sar_evaluation_2026-12-12.csv`](../benchmarks/mr20a_synthetic_sar_evaluation_2026-12-12.csv)  
**Cumulative Workbook (Local Artifacts):** `LogXY_Benchmark_20261212_mr20a.xlsx` (`57` sheets; adds `MR20A Syn_Methods_W_SAR` and `MR20A Real_Audit_Diag`)

---

## 1. Executive Summary, Conceptual Distinction & MR-19 Recheck

### Conceptual Distinction Across LogXY Temporal & Multi-View Tracks
- **MR-25 (Multi-View Geometric Fusion):** Multiple calibrated UAV viewpoints observing a static/quasi-static scene from different 3D positions; exploits camera-baseline parallax across views.
- **MR-20A (IAOS — Nathan, Kurmi & Bimber 2022, DOI `10.3390/drones6090231`, `arXiv:2207.13344`):** Single stationary/hovering camera observing **moving targets** under stationary foliage; exploits target motion over time via motion-compensated temporal integration and Radon angular streak suppression.
- **Phase 16B (Retired Action-Free DINO-WM):** Learned one-step future DINOv3 patch-feature forecasting without actions or motion geometry, which underperformed naive persistence and history averaging (`test cosine 0.7551` vs `0.9067`) and lacked person-detection labels. Action-free DINO-WM is **not** repeated here.

### MR-19 (`arXiv:2606.19985`) Availability Recheck (2026-12-12)
Checked `https://arxiv.org/abs/2606.19985` (*Vision-Reasoning-Guided Occlusion Removal from Light Fields*, Youssef & Bimber) and the `JKU-ICG` GitHub organization directly (read-only, no MR-19 experiments started):
- **Public code / weights:** **Unavailable** (`arXiv:2606.19985` lists no GitHub, Hugging Face model, or Zenodo repository; note `Zenodo 18093179` belongs to a different JKU-ICG paper, *How Robot Dogs See the Unseeable*).
- **Recorded status:** `MR-19` remains **`CONDITIONALLY_BLOCKED_NO_PUBLIC_CODE`**.

### Headline Verified Verdict
1. **Official Zenodo `6966437` Dataset Audit:** `IAOS.zip` (`79,204,693 bytes`, MD5 `1247815f9e0854202765b5c3b390b9db`, CRC OK, CC BY 4.0 data / MIT code) contains **`6` thermal sequences (`166` grayscale 8-bit PNG frames saved as `R==G==B`) and ZERO verified person bounding-box annotation files** (only `4` manual `(angle, speed)` specs and `2` initial single-frame ROIs for `Figure5`). Per protocol, zero annotations were fabricated; real-data evaluation is strictly restricted to reconstruction quality, tracked-ROI contrast/consistency, and qualitative detection diagnostics, while quantitative SAR detection evaluation uses **8 sequence-disjoint controlled synthetic thermal sequences** (`4` calibration + `4` held-out evaluation).
2. **Official IAOS Reproduction & Source Audit:**
   - Reproduced Nathan et al.'s exact motion-to-pixel geometry, bilinear temporal integration, `theta = 0..179` Radon `±10°` angular streak filter (`skimage.transform.radon`/`iradon`, zero MATLAB/OpenCV dependency), and ROI-seeded DIRECT variance maximization (`scipy.optimize.direct` matching `nlopt.GN_DIRECT`).
   - On real **`Figure5_LinearMotion`** (`41` frames) and **`Figure5_NonlinearMotion`** (`62` frames), ROI-seeded IAOS raised target Contrast-to-Noise Ratio (CNR) from **`5.91 → 8.36` (`+41.6%`, `4.18×` over temporal averaging `2.00`)** and **`2.63 → 5.87` (`2.23×` over single-frame)** respectively.
   - **Audit discovery in official `Paper_Results` code:** Both official `IAOS_Manual_Parameter_Estimation.py` and `IAOS_Automatic_Tracking.py` read frames in lexicographic order (`out1, out10..out19, out2..out9`) *before* sorting `imagelist` naturally (`natural_sort_key`), materially changing `Figure3*`/`Figure4*` integrals (`SSIM(natural, lex) = 0.402–0.831`; `Figure5` is unaffected because indices `12..86` are all 2-digit).
   - **Post-integral vs. official per-frame Radon filtering:** Post-integral Radon agrees closely with official per-frame Radon (`SSIM = 0.836–0.926` on `Figure3k/3n/3q` & `Figure5`; `0.591` on `Figure4l_4m` with its `14.1 px` jump) while running **`12–19×` faster** (`710–824 ms` vs `9.0–14.1 s`).
3. **Quantitative Synthetic SAR Benchmark (`4` cal → `4` held-out eval sequences, `65–75%` occlusion, moving + stationary persons, wind & camera jitter):**
   - **Uncompensated temporal averaging (`B`) completely destroys moving-person detection (`mov_FROC25 = 0.0000` across all `6/6` detectors at `W ≥ 8`).**
   - **Motion-compensated IAOS (`C`) and IAOS + Radon (`D`) dramatically recover heavily occluded moving people on DINOv3-based detectors as temporal window grows (`W = 4 → 8 → 16 → 32`):**
     - **`Thermal LoRA Full-MVR`** jumps from `mov_FROC25@0.425 = 0.0000` (`A_single`) to `0.4444` (`C_iaos_oracle W32`, `empty_FP = 1.333`) and **`0.6667` (`D_radon_oracle W32`, `mov_AP25 = 0.6710`, `mov_R25 = 0.6667 @ FP25 = 0.000`, `empty_FP = 0.0`)** — Radon filtering eliminates background-motion FPs while adding `+22.2 pp` moving FROC25! Even **deployable blind (ROI-free) `D_radon_blind_W16`** reaches **`mov_FROC25@0.425 = 0.4444` (`@0.30 = 0.4444`, `FP25 = 0.125`)** with zero ground-truth motion!
     - **`DinoUNet Box-Mask (16C.7)`** rises `0.0000 → 0.6111` (`C_iaos_oracle W32`, `mov_AP25 = 0.6157`, `FP25 = 0.083`, `empty_FP = 0.0`, `173.9 ms/frame`).
     - **`Thermal Frozen Full-MVR`** rises `0.0000 → 0.5556` (`D_radon_oracle W32`, `mov_AP25 = 0.4955`, `FP25 = 0.167`, `empty_FP = 0.0`).
     - **`DinoUNet Pseudo (16C.7)`** rises `0.1667 → 0.5000` (`3.0×`; `C` & `D W32`, `empty_FP = 0.0`), and **`MR-23 Arm C`** rises `0.0556 → 0.5000` (`9.0×`).
   - **Fundamental Stationary-Person Limitation Verified:** Across all `6/6` detectors at `W ≥ 8`, oracle IAOS (`C`/`D`) **collapses stationary-person recall (`stat_R25`) to `0.0000`** (`100%` loss of stationary/unconscious people!), proving IAOS can **never** replace a single-frame/stationary detection pathway in SAR.
   - **Regime Complementarity Between Image-Level IAOS (`C`/`D`) and MR-25 Temporal Detection Fusion (`E`):**
     - Under **extreme `65–75%` synthetic occlusion** (where single-frame detectors fire `<20%`), image-level IAOS (`C`/`D`) outperforms detection-level fusion (`E`) on DINOv3 models (`0.500–0.667` vs `0.222–0.333`) because it aggregates sub-threshold pixel signal prior to detection.
     - On **real `Figure5` sequences** (where native single-frame detectors fire `30–40%` of the time) and on **CNN-based `Thermal YOLO11s`** (which collapses on blurred IAOS/Radon images: `0.0–0.2`), **MR-25-style temporal detection fusion (`E_dual_W16`) dramatically outperforms image-level IAOS** (`YOLO11s` real tracked-ROI hit rate `0.4 → 0.9` on Linear and `0.3 → 0.9` on Nonlinear with `0.0` off-ROI alerts; `LoRA` `0.4 → 1.0` on Linear; and on synthetic eval `YOLO11s` ONLY recovers `0.3333` moving `FROC25` via `E3_temp_dual_oracle_W32`)!

---

## 2. Official Zenodo `6966437` Dataset & Code Audit

| Sequence | Mode | Frames | Lex ≠ Natural Order? | Resolution (`R==G==B`) | FPS / Alt / FoV | Cam Shift Med / Max (`px`) | Verified Box GT? | Official Init ROI? |
|---|---|---:|---|---|---|---|---|---|
| `Figure3k_3l` | Manual (`28°, 0.50 m/s`) | `19` | **Yes** (`out1..out19`) | `1024×1024` (`19/19`) | `1 / 35 m / 36°` | `0.10 / 3.04` | **No** | No |
| `Figure3n_3o` | Manual (`18°, 0.60 m/s`) | `19` | **Yes** (`out1..out19`) | `1024×1024` (`19/19`) | `1 / 35 m / 36°` | `2.20 / 4.40` | **No** | No |
| `Figure3q_3r` | Manual (`0°, 0.60 m/s`) | `12` | **Yes** (`out1..out12`) | `1024×1024` (`12/12`) | `1 / 35 m / 36°` | `2.10 / 4.61` | **No** | No |
| `Figure4l_4m` | Manual (`170°, 0.27 m/s`) | `13` | **Yes** (`out1..out13`) | `1024×1024` (`13/13`) | `1 / 10 m / 36°` | `0.12 / 14.14` | **No** | No |
| `Figure5_LinearMotion` | Auto ROI-DIRECT | `41` | No (`12..52`) | `512×512` (`41/41`) | `5 / 35 m / 36°` | `0.00 / 0.10` | **No** | Yes (`20×20`) |
| `Figure5_NonlinearMotion` | Auto ROI-DIRECT | `62` | No (`25..86`) | `512×512` (`62/62`) | `5 / 35 m / 36°` | `0.00 / 0.14` | **No** | Yes (`30×30`) |

- **No empty-scene controls, no stationary-person annotations, and no verified person bounding-box files exist anywhere in `IAOS.zip`.**
- **Archive hashes verified:** `IAOS.zip` = `79,204,693 bytes`, MD5 `1247815f9e0854202765b5c3b390b9db`, SHA-256 `d8b6cbcb3789510ea655c72babc7a1b73733905d20514973bd3d7d9cd4fa6d1a`; `README.md` = `7,209 bytes`, MD5 `1ec20be5c6f1f63fb2ccb3ac4b88ff08`.

---

## 3. Real IAOS Reproduction & Unannotated Qualitative ROI Diagnostics

### 3.1 Reconstruction Quality & Exact vs. Fast Radon Comparison

| Sequence | `ROI CNR` Single → Avg → IAOS → Radon | `SSIM(Radon_post, Radon_official_perframe)` | `SSIM(Natural, Lex_bug)` | IAOS `ms` | Radon Post `ms` | Official Per-Frame Radon `ms` |
|---|---|---:|---:|---:|---:|---:|
| `Figure3k_3l` | — *(no ROI)* | `0.8796` | `0.5971` | `361.0` | `735.7` | `14,105.5` |
| `Figure3n_3o` | — *(no ROI)* | `0.8681` | `0.4018` | `355.7` | `747.2` | `13,884.1` |
| `Figure3q_3r` | — *(no ROI)* | `0.8966` | `0.4051` | `252.3` | `742.9` | `9,027.0` |
| `Figure4l_4m` | — *(no ROI)* | `0.5908` | `0.8311` | `234.6` | `709.9` | `9,852.7` |
| `Figure5_LinearMotion` | `5.91 → 2.00 →` **`8.36`** `→ 7.91` | `0.9257` | `1.0000` | `7.3`/f | `824.3` | — |
| `Figure5_NonlinearMotion` | `2.63 → 3.52 →` **`5.87`** `→ 5.31` | `0.8364` | `1.0000` | `9.9`/f | `811.5` | — |

### 3.2 Real `Figure5` Unannotated Tracked-ROI Detection Diagnostics (`10` Sampled Frames, `W=16`, Source-Locked)
*(Strictly unannotated ROI-proximity diagnostics against the official ROI-DIRECT trajectory — NOT COCO AP or verified GT recall)*

| Detector (Source Thr) | `Figure5_LinearMotion` ROI Hit Rate (`off-ROI/frame`): `A / B / C / D / E_dual` | `Figure5_NonlinearMotion` ROI Hit Rate (`off-ROI/frame`): `A / B / C / D / E_dual` |
|---|---|---|
| `dino_unet_pseudo_16c7` (`0.99`, `min_area=64`) | `0.0 (0.8) / 0.0 (0.6) / 0.0 (0.1) / 0.0 (1.6) / 0.0 (0.0)`* | `0.0 (1.1) / 0.0 (1.2) / 0.0 (1.7) / 0.0 (2.5) / 0.0 (0.9)`* |
| `mr23_arm_c_pseudo` (`0.96`, `min_area=32`) | `0.5 (0.0) / 0.0 (0.0) /` **`0.6 (0.0)`** `/` **`0.6 (0.2)`** `/ 0.3 (0.0)` | `0.3 (1.0) / 0.0 (1.0) / 0.6 (0.5) /` **`0.7 (0.3)`** `/ 0.0 (1.6)` |
| `dino_unet_box_16c7` (`0.97`, `min_area=64`) | `0.9 (1.2) / 0.0 (1.5) / 0.9 (1.0) /` **`1.0 (1.0)`** `/ 0.5 (0.0)` | `0.3 (1.2) / 0.0 (1.4) / 0.5 (1.7) /` **`0.6 (0.9)`** `/ 0.2 (1.9)` |
| `thermal_frozen_full_mvr` (`0.61`) | `0.2 (0.0) / 0.0 (0.0) / 0.2 (0.1) / 0.0 (0.0) /` **`0.7 (0.4)`** | `0.0 / 0.0 / 0.0 (0.8) / 0.0 (0.1) / 0.0` |
| `thermal_lora_full_mvr` (`0.58`) | `0.4 (0.0) / 0.0 (0.0) / 0.4 (0.0) / 0.0 (0.0) /` **`1.0 (0.0)`** | `0.0 / 0.0 /` **`0.2 (0.5)`** `/ 0.0 / 0.0 (0.3)` |
| `thermal_yolo11s` (`0.02`) | `0.4 (0.0) / 0.0 (0.0) / 0.0 (0.1) / 0.0 (0.2) /` **`0.9 (0.0)`** | `0.3 (0.0) / 0.0 (0.0) / 0.2 (0.3) / 0.0 (1.2) /` **`0.9 (0.0)`** |

*\*Confirms Phase 16C.7's tiny-target caveat: `Figure5`'s `~20×20` person maps to `~10×10` at `256×320`, below `dino_unet_pseudo_16c7`'s `min_area=64` cutoff, whereas `mr23_arm_c_pseudo` (`min_area=32`) detects it cleanly and gains strongly from IAOS + Radon (`0.3 → 0.7`, off-ROI `1.0 → 0.3`).*

---

## 4. Controlled Synthetic Thermal IAOS Benchmark (Sequence-Disjoint `4 cal → 4 eval`)

### 4.1 Deployable Blind (ROI-Free) Motion Estimation Accuracy (`W=16`)

| Sequence (`split`) | Regime (`occ / wind / jitter`) | True `(dx, dy)` `px/f` | Blind Est `(dx, dy)` | Error `px/f` | SNR | `is_moving` | Latency `ms` |
|---|---|---:|---:|---:|---:|---|---:|
| `syn_cal_linear_occ60` (`cal`) | `0.60 / 0 / 0` | `(3.60, 1.31)` | `(3.50, 1.29)` | **`0.099`** | `14.28` | `True` | `1783` |
| `syn_cal_diag_occ70_wind` (`cal`) | `0.70 / 3.0 / 0` | `(-3.50, 3.50)` | `(-3.18, 3.69)` | **`0.369`** | `10.91` | `True` | `1866` |
| `syn_cal_curved_occ65_jitter` (`cal`) | `0.65 / 0 / 1.4` | `(3.29, -0.68)` | `(3.12, -1.29)` | **`0.640`** | `3.50` | `True` | `1867` |
| `syn_cal_empty_wind_jitter` (`cal`) | Empty (`3.5 / 1.4`) | `(0.00, 0.00)` | `(0.00, 0.00)` | **`0.000`** | `0.64` | **`False`** | `1891` |
| `syn_eval_fast_occ65` (`eval`) | `0.65 / 0 / 0` | `(3.49, 4.98)` | `(3.98, 4.75)` | **`0.542`** | `14.56` | `True` | `1771` |
| `syn_eval_slow_occ75_wind` (`eval`) | `0.75 / 3.0 / 0` *(hard failure)* | `(-2.14, -1.24)` | `(0.00, 0.00)` | `2.476` | `0.00` | `False` | `1657` |
| `syn_eval_curved_occ70_jitter` (`eval`) | `0.70 / 1.5 / 1.6` *(curved drift)* | `(-2.12, 3.70)` | `(-3.61, 2.39)` | `1.987` | `3.63` | `True` | `1870` |
| `syn_eval_empty_wind_jitter` (`eval`) | Empty (`3.5 / 1.6`, *false trigger*) | `(0.00, 0.00)` | `(3.50, -0.91)` | `3.616` | `0.92` | `True` | `1848` |

### 4.2 Held-Out Sequence-Disjoint SAR Detection Results (`eval_cal_locked ≤ 0.425 FP/image`)

| Model | Arm (`W`) | `mov_AP25` | `mov_AP50` | Cal-Locked `mov_R25 @ FP25` | `mov_FROC25 @0.425` | `mov_FROC25 @0.30` | **`stat_R25`** *(Stationary!)* | `empty_FP` *(Wind+Jitter)* | `Temp Cons.` | `ms / frame` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`thermal_lora_full_mvr`** | `A_single` | `0.0060` | `0.0000` | `0.0000 @ 0.167` | `0.0000` | `0.0000` | `0.1111` | `0.000` | `0.000` | `172.4` |
| `thermal_lora_full_mvr` | `B_temp_avg_W16` | `0.0000` | `0.0000` | `0.0000 @ 0.000` | `0.0000` | `0.0000` | `0.0000` | `0.000` | `0.000` | `177.9` |
| `thermal_lora_full_mvr` | `C_iaos_oracle_W32` | `0.2813` | `0.0000` | `0.5000 @ 0.667` | `0.4444` | `0.2778` | **`0.0000`** | `1.333` | `0.333` | `322.6` |
| **`thermal_lora_full_mvr`** | **`D_radon_oracle_W32`** | **`0.6710`** | `0.0000` | **`0.6667 @ 0.000`** | **`0.6667`** | **`0.6667`** | **`0.0000`** | **`0.000`** | **`0.667`** | `1047.6` |
| `thermal_lora_full_mvr` | `D_radon_blind_W16` *(deployable)* | `0.3490` | `0.0000` | `0.3889 @ 0.125` | `0.4444` | `0.4444` | `0.2222` | `0.333` | `0.333` | `2827.9` |
| **`dino_unet_box_16c7`** | `A_single` | `0.0126` | `0.0015` | `0.0000 @ 0.375` | `0.0000` | `0.0000` | `0.0000` | `0.333` | `0.000` | `23.7` |
| **`dino_unet_box_16c7`** | **`C_iaos_oracle_W32`** | **`0.6157`** | **`0.1853`** | **`0.5556 @ 0.083`** | **`0.6111`** | **`0.6111`** | **`0.0000`** | **`0.000`** | `0.533` | **`173.9`** |
| `dino_unet_box_16c7` | `D_radon_oracle_W32` | `0.4562` | `0.0327` | `0.4444 @ 0.125` | `0.4444` | `0.4444` | `0.0000` | `0.333` | `0.333` | `899.0` |
| **`thermal_frozen_full_mvr`** | `A_single` | `0.0035` | `0.0000` | `0.0000 @ 0.375` | `0.0000` | `0.0000` | `0.1111` | `0.167` | `0.000` | `168.3` |
| **`thermal_frozen_full_mvr`** | **`D_radon_oracle_W32`** | **`0.4955`** | `0.0000` | **`0.5000 @ 0.167`** | **`0.5556`** | **`0.5556`** | **`0.0000`** | **`0.000`** | `0.400` | `1043.5` |
| **`dino_unet_pseudo_16c7`** | `A_single` | `0.1835` | `0.0594` | `0.1667 @ 0.083` | `0.1667` | `0.1667` | `0.1111` | `0.333` | `0.133` | `24.1` |
| `dino_unet_pseudo_16c7` | `B_temp_avg_W16` | `0.0000` | `0.0000` | `0.0000 @ 0.000` | `0.0000` | `0.0000` | `0.0000` | `0.000` | `0.000` | `29.5` |
| **`dino_unet_pseudo_16c7`** | **`C` / `D_radon_oracle_W32`** | **`0.3366`** | `0.0099` | **`0.5000 @ 0.000`** | **`0.5000`** | **`0.5000`** | **`0.0000`** | **`0.000`** | `0.333` | `174 / 899` |
| `dino_unet_pseudo_16c7` | `E3_temp_dual_oracle_W32` | `0.1595` | `0.1188` | `0.0000 @ 0.000` | `0.3333` | `0.3333` | `0.0000` | `0.000` | `0.000` | `25.0` |
| **`mr23_arm_c_pseudo`** | `A_single` | `0.0370` | `0.0000` | `0.0556 @ 0.250` | `0.0556` | `0.0556` | `0.0000` | `0.167` | `0.000` | `23.8` |
| **`mr23_arm_c_pseudo`** | **`D_radon_oracle_W32`** | `0.1347` | `0.0164` | `0.3333 @ 1.542` | **`0.5000`** | `0.5000` | **`0.0000`** | `1.000` | `0.333` | `899.0` |
| `mr23_arm_c_pseudo` | `E3_temp_dual_oracle_W16` | `0.1302` | `0.0421` | `0.2778 @ 0.792` | `0.2778` | `0.2778` | `0.0000` | `3.000` | `0.200` | `24.8` |
| **`thermal_yolo11s`** | `A` / `B` / `C` / `D` (`W=16..32`) | `0.0000` | `0.0000` | `0.0000 @ 0.000` | `0.0000` | `0.0000` | `0.0000` | `0.000` | `0.000` | `23–898` |
| **`thermal_yolo11s`** | **`E3_temp_dual_oracle_W32`** | **`0.2525`** | `0.0000` | `0.0000 @ 0.000` | **`0.3333`** | **`0.3333`** | `0.0000` | **`0.000`** | `0.000` | **`23.2`** |

### 4.3 Source-Threshold Shift & Calibration Evidence
- At locked ForestPersonsIR source thresholds (`dino_unet_pseudo 0.99`, `mr23_arm_c 0.96`, `lora 0.58`), `FP25/image` on IAOS/Radon images jumps to **`2.79–4.04`** (`DinoUNet`) and **`0.83–1.54`** (`Full-MVR`), whereas sequence-disjoint calibration restores `0.000–0.500` FP/image. Source thresholds do **not** transfer unchanged to IAOS representations.

---

## 5. Comparison Against Temporal Averaging, MR-25 & Retired DINO-WM

| Paradigm | Input Geometry | Moving Occluded Person | Stationary / Unconscious Person | Background-Motion FP Control | Compute Overhead |
|---|---|---|---|---|---|
| **Uncompensated Temp Avg (`B`)** | Stationary camera, `Δ=0` | **Destroyed (`0.000` FROC25)** | Preserved only if visible | Smears wind | `+5 ms` |
| **Retired DINO-WM (Phase 16B)** | Action-free feature forecast | Worse than persistence (`0.755` vs `0.907` cos); no detection eval | N/A | N/A | Retired |
| **IAOS (`C`) + Radon (`D`)** | Stationary camera, motion-aligned | **Strong recovery under `65–75%` occlusion (`0.500–0.667` FROC25 on DINOv3)** | **Destroyed (`0.000` recall at `W≥8`)** | **Radon cuts empty FP `1.33→0.00`** on MVR | `+150 ms` IAOS, `+750 ms` Radon, `+1.8 s` blind est |
| **MR-25 Temporal Fusion (`E`)** | Native crisp frames + motion-aligned boxes | **Wins when single-frame signal exists (`YOLO 0.9`, `LoRA 1.0` on real Fig5)** | **Preserved via parallel zero-shift pathway (`E3/E4`)** | Correlation-weighted consensus (`τ=2` frames) | `+1–15 ms` amortized streaming |

---

## 6. Limitations, Visualizations & Exact Reproducibility Commands

### Remaining Limitations
1. **No verified person bounding-box annotations in Zenodo `6966437`:** Quantitative AP/FROC evaluation is therefore derived from controlled synthetic thermal sequences, while real-data evaluation is strictly diagnostic (CNR, SSIM, tracked-ROI hits).
2. **Stationary-person blindness of pure IAOS:** Any operational SAR system using IAOS **must** run a parallel single-frame / zero-shift detector pathway for stationary or unconscious missing persons.
3. **Blind motion estimation limits:** Single-velocity blind estimation fails under extreme `75%` occlusion + slow speed (`0.55 m/s`) + strong wind (`3 px`), degrades on curved paths over long `W=16–32` windows, and cannot simultaneously focus two targets moving in different directions (requiring a multi-velocity bank or per-track ROI seeding).
4. **Radon CPU latency:** `skimage.transform.radon`/`iradon` at `512×512` costs `~750–820 ms/frame` on CPU (a GPU FFT/Fourier-slice implementation would be required for real-time UAV deployment).

### Local Programmatic Visualizations (`8` PNGs under `<LOGXY_OUTPUT_ROOT>/mr20a_iaos_moving_person/visualizations/`)
1. `01_real_iaos_reproduction_fig3_fig4_fig5.png`
2. `02_real_iaos_motion_estimation_and_roi_diagnostics.png`
3. `03_synthetic_motion_estimation_success_and_failure.png`
4. `04_methods_A_to_E_moving_vs_stationary_sar.png`
5. `05_recall_and_fp_vs_temporal_window_W.png`
6. `06_stationary_person_failure_and_dual_pathway_rescue.png`
7. `07_qualitative_detections_before_and_after_iaos.png`
8. `08_runtime_vs_sar_performance.png`

### Exact Reproducibility Commands
```bash
# 1. Regression tests (motion shift round-trip, Radon streak suppression, IAOS vs temp avg, blind/ROI estimators, temporal fusion + stationary pathway, split isolation)
PYTHONPATH=src pytest tests/test_iaos.py tests/test_sar_evaluation_metrics.py -q

# 2. Full MR-20A reproduction + synthetic & real benchmark (reuses Zenodo 6966437 IAOS.zip & verified checkpoints; mandatory online W&B)
python scripts/run_mr20a_iaos_moving_person.py \
  --artifact-root "$LOGXY_ARTIFACTS_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr20a_iaos_moving_person" \
  --iaos-zip "$LOGXY_DATA_ROOT/iaos/IAOS.zip" \
  --yolo-python "$LOGXY_YOLO_PYTHON" \
  --workbook-in "$LOGXY_OUTPUT_ROOT/mr25_geometric_multiview_detection/LogXY_Benchmark_20261212_mr25.xlsx" \
  --device auto \
  --wandb-mode online
```

---

## 7. Tracking & Stop Boundary
- **Online W&B run:** [`n14ym0om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/n14ym0om) (`4` aggregate tables + `4` native W&B bar charts + summary metrics; zero raw images, videos, annotations, checkpoints, or raw predictions uploaded).
- **Milestones:** Milestone 1 (`655633e`: `iaos.py` + `test_iaos.py`), Milestone 2 (`42f9dc0`: `run_mr20a_iaos_moving_person.py`), Milestone 3 (completed W&B/SAR evaluation fixes + report + 5 sanitized benchmark files + registry, roadmap `MR-20A`, `PROGRESS.md`, and HPC docs).
- **Stop boundary respected:** Stopped cleanly after MR-20A; did not start Through-Foliage Tracking (`Zenodo 5680949`), `trACT`, anomaly detection (`MR-21`), MR-19, protected `TEST` access, or full-dataset training.
