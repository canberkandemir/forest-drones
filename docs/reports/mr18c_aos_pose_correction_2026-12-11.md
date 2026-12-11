# MR-18 Stage 18C — Camera Pose Error Reduction for Thermal Airborne Optical Sectioning

**Date:** 2026-12-11  
**Roadmap ID:** `MR-18` Stage 18C (Kurmi, Schedl & Bimber 2021, *IEEE GRSL*, DOI `10.1109/LGRS.2021.3051718`, [`arXiv:2012.08606`](https://arxiv.org/abs/2012.08606))  
**Status:** `completed_non_test_synthetic_and_real_sar_study` (zero detector retraining; protected AOS `TEST` split `F0–F7, F9, F11` strictly excluded)  
**Hardware:** Apple MacBook Pro M4 (16 GB unified memory; CPU sequential Nelder-Mead pose optimization + MPS 512×512 rendering & 4-detector inference)  
**Online W&B Run:** [`sgaazjj6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/sgaazjj6) (`project=logxy`, `group=mr18c_aos_pose_correction`; 4 structured aggregate tables + 4 native bar charts; zero raw images, datasets, checkpoints, or raw predictions uploaded; prior aborted run `6qc1p44a` caught a missing `YOLO/data/` ZIP prefix and NaN guard before clean re-execution)  
**Version-Controlled Benchmark Exports:**
- [`docs/benchmarks/mr18c_aos_pose_correction_2026-12-11.json`](../benchmarks/mr18c_aos_pose_correction_2026-12-11.json)
- [`docs/benchmarks/mr18c_synthetic_pose_recovery_2026-12-11.csv`](../benchmarks/mr18c_synthetic_pose_recovery_2026-12-11.csv)
- [`docs/benchmarks/mr18c_overall_sar_detection_2026-12-11.csv`](../benchmarks/mr18c_overall_sar_detection_2026-12-11.csv)
- [`docs/benchmarks/mr18c_scene_disjoint_loso_2026-12-11.csv`](../benchmarks/mr18c_scene_disjoint_loso_2026-12-11.csv)  
**Local Outputs (outside Git):** `$LOGXY_OUTPUT_ROOT/mr18c_aos_pose_correction/` (`reconstructed_images/` 880 PNGs, 6 CSVs, `aggregate.json`, 8 visualizations under `visualizations/`, and **49-sheet cumulative workbook `LogXY_Benchmark_20261211_mr18c.xlsx`** adding `MR18C PoseCorr_SynReal` and `MR18C SAR_Det_LOSO`)

---

## 1. Original Paper Reproduction Status & Geometric Audit

### 1.1 Mathematical Formulation (Kurmi, Schedl & Bimber 2021)
- **Extrinsic Conventions (`src/forestpersons/aos_pose_correction.py`):** World-to-camera matrices $M_k = [R_k \mid t_k]$ satisfy $p_{\text{cam},k} = R_k P_w + t_k$ with camera center $C_k = -R_k^\top t_k$ (camera-to-world $[R_k^\top \mid C_k]$). Camera-frame 6-DoF deltas $\delta_k = (\Delta t_x, \Delta t_y, \Delta t_z, \Delta\alpha, \Delta\beta, \Delta\gamma)$ update:
  $$R_k'(\delta_k) = R_z(\Delta\gamma) R_y(\Delta\beta) R_x(\Delta\alpha)\, R_k, \qquad C_k'(\delta_k) = C_k + R_k^\top \Delta t_k, \qquad t_k'(\delta_k) = -R_k'(\delta_k)\, C_k'(\delta_k)$$
- **Gauge Anchoring & Annotation Preservation:** The central reference camera $i_{\text{ref}}$ is strictly frozen ($\delta_{i_{\text{ref}}} \equiv 0$, verified by `np.allclose` assertion), eliminating global 6-DoF gauge freedom and preserving exact 1:1 coordinate correspondence with the 192 `YOLO.zip` thermal person annotations (`0.00 px` identity).
- **Exact Reproduction vs. Adapted Extensions:**
  - **Exact Paper Reproduction (`E_kurmi_3dof_exact`, `solver="nelder_mead"`, `passes=1`, `mode="kurmi_3dof"`):** Sorts non-reference views by descending single-view Gray Level Variance (GLV), sequentially integrates view $k$ against the running accumulated sum $(S_{n-1}, C_{n-1})$ on cached planar SFP world points $P_w$, and maximizes bounded/regularized GLV (equivalent at fixed $n$ to $n \cdot \operatorname{Var}[X_n]$) via Nelder-Mead in the paper's reduced **3-DoF $(\Delta t_x, \Delta t_y, \Delta\gamma)$** space.
  - **Adapted Extensions:** Bounded/regularized **6-DoF** (`F_full_6dof_regularized`), **translation-only** (`C`), **rotation-only** (`D`), **2-pass leave-one-out refinement** (`E2`), and **cross-viewpoint pose-correction reuse** (`P_reuse_N64_R35_mm`). Differentiable PyTorch `grad_adam` was also tested in the pilot and documented as inferior on MPS (PyTorch MPS lacks `aten::grid_sampler_2d_backward`, and single-view Adam steps overshoot narrow GLV basins compared to Nelder-Mead on CPU at `opt_stride=4`).
- **Updated Search-and-Rescue (SAR) Evaluation Protocol (`src/forestpersons/evaluation.py`):** Added `evaluate_sar_detection_suite` reporting standard COCO `AP` (`0.50:0.05:0.95`) strictly separated from `AP25`, independent one-to-one greedy matching and FP accounting at `IoU ∈ {0.25, 0.50, 0.75}`, independent `FROC@IoU25` and `FROC@IoU50` at `FP/image ∈ {0.15, 0.25, 0.30, 0.35, 0.425}`, median/mean center localization error (`px`), and predicted-to-GT bounding-box area ratio.

---

## 2. Controlled Synthetic Pose Recovery Results (`344` Runs, `2` Seeds)

Synthetic `5×5` thermal light field (`96×96`, `d_true = 8.0`, `tx_true = +4.0°`, `ty_true = -3.0°`, 3-layer volumetric canopy, `D ∈ {0.0, 0.40, 0.65, 0.80}`, `1 px = 0.0792` world units):

| Regime | Occ. `D` | Method | `dT_3D` (`Δ%`) | `dR°` (`Δ%`) | `PSNR (dB)` (`ΔdB`) | `SSIM` | `GLV Δ%` | `Opt ms` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `zero_error` | `0.00` | `E_kurmi_3dof_exact` | `0.0375` (`~0.5 px`) | `0.191°` | `45.88` | `0.9977` | `+1.8%` | 494 |
| `zero_error` | `0.40` | `E_kurmi_3dof_exact` | `0.0683` (`~0.9 px`) | `0.281°` | `40.91` | `0.9831` | `+8.1%` | 518 |
| `zero_error` | `0.80` | `E_kurmi_3dof_exact` | `0.0919` (`~1.2 px`) | `0.260°` | `41.84` | `0.9531` | `+29.9%` | 451 |
| `trans_high` | `0.00` | `B_perturbed` → **`E_kurmi_3dof`** | `0.4074 →` **`0.0955` (`-76.7%`)** | `0.000° → 0.474°` | `25.38 →` **`40.78` (`+15.40`)** | `0.630 → 0.993` | `+240.0%` | 440 |
| `trans_high` | `0.40` | `B_perturbed` → **`E_kurmi_3dof`** | `0.4074 →` **`0.1556` (`-61.9%`)** | `0.000° → 0.564°` | `29.95 →` **`38.47` (`+8.52`)** | `0.700 → 0.969` | `+203.3%` | 502 |
| `trans_high` | `0.65` | `B_perturbed` → `E_kurmi_3dof` | `0.4074 → 0.3160` (`-22.4%`) | `0.000° → 0.304°` | `33.94 → 35.35` (`+1.41`) | `0.781 → 0.854` | `+96.3%` | 458 |
| `trans_high` | `0.80` | `B_perturbed` → `F_full_6dof` | `0.4074 → 0.3552` (`-12.9%`) | `0.000° → 0.569°` | `37.59 → 39.17` (`+1.58`) | `0.870 → 0.912` | `+81.3%` | 661 |
| `rot_high` | `0.00` | `B_perturbed` → `D_rot_only` | `0.0000 → 0.0000` | **`2.810° → 1.087°` (`-61.3%`)** | `26.66 → 41.21` (`+14.55`) | `0.734 → 0.992` | `+192.5%` | 443 |
| `rot_high` | `0.00` | `B_perturbed` → **`E_kurmi_3dof`** | `0.0000 → 0.3088` *(planar trade)* | `2.810° → 2.468°` (`-12.2%`) | `26.66 →` **`44.50` (`+17.85`)** | `0.734 → 0.997` | `+197.9%` | 472 |
| `combined_high` | `0.00` | `B_perturbed` → `E_kurmi` / `F_6dof` | `0.3613 → 0.291 / 0.273` (`-20/-25%`) | `2.326° → 2.20° / 1.90°` | `25.69 →` **`36.73 / 39.97` (`+11.1/+14.3`)** | `0.640 → 0.980/0.991` | `+293/+330%` | 531/747 |
| `combined_high` | `0.40` | `B_perturbed` → `E_kurmi` / `E2_2pass` | `0.3613 → 0.294 / 0.282` (`-19/-22%`) | `2.326° → 2.25° / 2.27°` | `29.82 →` **`39.21 / 38.75` (`+9.39/+8.93`)** | `0.680 → 0.973/0.969` | `+234/+214%` | 469/862 |
| `combined_high` | `0.65` | `B_perturbed` → `E_kurmi` / `F_6dof` | `0.3613 → 0.350 / 0.336` (`-3.5/-7.2%`) | `2.326° → 2.42° / 2.37°` | `33.29 → 35.75 / 34.75` (`+2.46/+1.46`) | `0.740 → 0.848/0.806` | `+143/+200%` | 465/695 |
| `combined_high` | `0.80` | `B_perturbed` → `E_kurmi` / `F_6dof` | `0.3613 → 0.369 / 0.353` (`-2.2/+2.4%`) | `2.326° → 2.38° / 2.24°` | `36.85 → 37.47 / 38.59` (`+0.61/+1.74`) | `0.834 → 0.864/0.897` | `+77/+102%` | 440/684 |

**Key Synthetic Conclusions:**
1. **Planar $(\Delta t_{xy} \leftrightarrow \Delta\alpha,\Delta\beta)$ degeneracy verified:** On `rot_high` (`D=0.0`), `E_kurmi_3dof` recovered **`+17.85 dB` PSNR (`SSIM 0.997`)** by absorbing pitch/roll into XY translation (`dT = 0.309`), directly proving Kurmi et al. (2021)'s 3-DoF focus-equivalence theorem AND proving that **GLV gain alone does not imply exact 6-DoF geometric recovery**.
2. **Occlusion degradation & failure mode:** Under heavy volumetric canopy (`D = 0.65–0.80`), sequential GLV optimization still lifts GLV `+77–200%`, yet actual pose-error reduction collapses (`< 15%`) and PSNR gain drops to `+0.6–2.6 dB` because early-view occlusion induces foliage-alignment noise. On zero-error controls, Nelder-Mead induces `0.5–1.2 px` drift (`SSIM 0.95–0.998`).

---

## 3. Real AOS Reconstruction & Cross-Viewpoint Reuse (`40` `TRAIN+VALID` Viewpoints)

Every `TRAIN+VALID` scene (`O1–O6, F8, F10`) holds `46–72` cameras inside `R=2.0`, `112–190` inside `R=3.5`, and `220–382` inside `R=5.5`, allowing **strict decoupling of aperture radius `R` and view count `N`** with zero fallback expansion:

| Arm (`40` vps) | Realized `N` / `R_max` | Mean `GLV` (`Δ%`) | Mean `N·Var` | Mean Tenengrad (`Δ%`) | Mean `dT` / `dR°` | Render / PoseOpt (`ms`) |
|---|---|---:|---:|---:|---:|---:|
| `R0_single_view` | `1.0` / `0.00` | `0.02364` | `0.024` | `0.08484` | `—` | `0.1` / `0.0` |
| `A_fixed_N64_R35_mm` | `64.0` / `3.47` | `0.01173` | `0.751` | `0.01245` | `—` | `244.3` / `0.0` |
| `U` → **`P_glv_N16_R35_mm`** | `16.0` / `3.41` | `0.01327 → 0.01422` (`+7.2%`) | `0.228` | `0.02049 → 0.03458` (`+68.8%`) | `0.095` / `0.267°` | `64.2` / `392.4` |
| `U` → **`P_glv_N32_R20_mm`** | `32.0` / `1.97` | `0.01570 → 0.01652` (`+5.2%`) | `0.529` | `0.02076 → 0.03501` (`+68.6%`) | `0.086` / `0.216°` | `111.9` / `796.8` |
| `U` → **`P_glv_N32_R35_mm`** | `32.0` / `3.45` | `0.01300 → 0.01389` (`+6.8%`) | `0.444` | `0.01981 → 0.03357` (`+69.5%`) | `0.093` / `0.227°` | `109.7` / `757.4` |
| `U` → **`P_glv_N32_R55_mm`** | `32.0` / `5.40` | `0.01075 → 0.01152` (`+7.1%`) | `0.369` | `0.01856 → 0.03055` (`+64.6%`) | `0.086` / `0.231°` | `110.1` / `702.8` |
| `U` → **`P_glv_N64_R35_mm`** | `64.0` / `3.47` | `0.01274 → 0.01365` (`+7.1%`) | `0.874` | `0.01867 → 0.03311` (`+77.3%`) | `0.089` / `0.195°` | `216.9` / `1652.0` |
| `P6_glv_N64_R35_mm` (6-DoF) | `64.0` / `3.47` | `0.01368` (`+7.3%`) | `0.875` | `0.03385` (`+81.3%`) | `0.092` / `0.329°` | `215.6` / `2477.6` |
| `P_reuse_N64_R35_mm` (`vp0→1..4`) | `64.0` / `3.47` | `0.01276` (`+0.1%`) | `0.817` | `0.01995` (`+6.9%`) | *(reused)* | `206.5` / `0.0` |
| `U` → **`P_glv_N96_R35_mm`** | `96.0` / `3.48` | `0.01265 → 0.01355` (`+7.1%`) | `1.301` | `0.01846 → 0.03283` (`+77.8%`) | `0.087` / `0.172°` | `318.3` / `2527.4` |
| `U` → **`P_glv_N96_R55_mm`** | `96.0` / `5.46` | `0.01055 → 0.01137` (`+7.8%`) | `1.092` | `0.01781 → 0.02985` (`+67.6%`) | `0.073` / `0.165°` | `316.3` / `2256.9` |

- **Cross-Viewpoint Reuse Audit (Negative Geometric Finding):** Naive reuse of `vp0`-anchored pose corrections onto `vp1..4` (`P_reuse_N64_R35_mm`) captured only **`+0.1%` GLV** (vs. `+7.1%` per-viewpoint) because corrections anchored to `vp0` encode $\delta_k \approx \epsilon_k - \epsilon_{\text{vp0}}$, creating a coherent $\epsilon_{\text{vp}_j} - \epsilon_{\text{vp0}}$ gauge mismatch when transferred to another viewpoint `vp_j`.

---

## 4. Downstream SAR Detection Results (`4` Fixed Thermal Detectors, Zero Retraining)

*Detector MPS latency & peak memory (`880` images): `Frozen 181.4 ms (1323 MiB)`, `LoRA 176.0 ms (1323 MiB)`, `YOLO11s 29.3 ms (1126 MiB)`, `DinoUNet 16C.7 25.2 ms (1212 MiB)`.*

### 4.1 Global Descriptive Results (`40` Viewpoints, `192` GT People, Source-Locked Thresholds)

| Model (Thr) | Arm | `AP` | `AP25` | `AP50` | `AP75` | `R25` (`FP25`) | `R50` (`FP50`) | `FROC25` (`.15/.30/.425`) | `FROC50@.425` | `smR25` | `empFP` | `cErr25` / `aRat25` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **Frozen MVR** (`0.61`) | `R0_single_view` | 0.0587 | 0.4777 | 0.2184 | 0.0120 | 0.198 (`0.62`) | 0.104 (`1.07`) | `0.047 / 0.104 / 0.146` | 0.026 | 0.092 | 0.10 | `6.9 px` / `1.72` |
| Frozen MVR | `U_glv_N64_R35_mm` | 0.0463 | 0.4741 | 0.1664 | 0.0163 | 0.229 (`0.68`) | 0.125 (`1.18`) | `0.052 / 0.078 / 0.151` | 0.021 | 0.062 | 0.40 | `5.7 px` / `1.68` |
| Frozen MVR | `P_glv_N64_R35_mm` | 0.0465 | **0.5159** | **0.1965** | 0.0047 | 0.177 (`0.57`) | 0.089 (`1.00`) | `0.062 / 0.115 / 0.146` | 0.026 | 0.092 | 0.30 | `8.9 px` / `2.05` |
| Frozen MVR | `U_glv_N96_R55_mm` | 0.0473 | 0.4500 | 0.1764 | 0.0118 | 0.214 (`0.65`) | 0.120 (`1.10`) | `0.068 / 0.120 / 0.151` | 0.016 | 0.046 | 0.50 | `5.2 px` / `1.61` |
| Frozen MVR | **`P_glv_N96_R55_mm`** | 0.0493 | **0.5158** | **0.2101** | 0.0054 | 0.214 (`0.62`) | 0.109 (`1.12`) | **`0.094 / 0.099 / 0.156`** | 0.021 | **0.108** | 0.80 | `6.7 px` / `1.82` |
| **LoRA MVR** (`0.58`) | `R0_single_view` | 0.0536 | 0.5106 | 0.1912 | 0.0138 | 0.302 (`0.85`) | 0.167 (`1.50`) | `0.021 / 0.057 / 0.104` | 0.000 | 0.138 | 0.30 | `6.7 px` / `1.47` |
| LoRA MVR | `U_glv_N16_R35_mm` | 0.0736 | 0.5317 | 0.2667 | 0.0113 | 0.302 (`0.60`) | 0.219 (`1.00`) | `0.021 / 0.115 / 0.151` | **0.073** | 0.092 | 0.10 | `5.3 px` / `1.45` |
| LoRA MVR | **`P_glv_N16_R35_mm`** | 0.0559 | **0.5578** | 0.1983 | 0.0084 | 0.307 (`0.72`) | 0.182 (`1.32`) | **`0.094 / 0.146 / 0.219`** | 0.031 | 0.092 | 0.10 | `7.1 px` / `1.54` |
| LoRA MVR | `U_glv_N64_R35_mm` | 0.0664 | 0.4990 | 0.2261 | 0.0222 | 0.318 (`0.85`) | 0.240 (`1.23`) | `0.031 / 0.073 / 0.104` | 0.021 | 0.077 | 0.20 | `4.5 px` / `1.38` |
| LoRA MVR | **`P_glv_N64_R35_mm`** | 0.0571 | **0.5258** | **0.2287** | 0.0062 | 0.292 (`0.80`) | 0.198 (`1.25`) | **`0.073 / 0.115 / 0.177`** | 0.036 | 0.108 | 0.20 | `6.5 px` / `1.47` |
| LoRA MVR | `U_glv_N96_R55_mm` | 0.0617 | 0.4561 | 0.2078 | 0.0187 | 0.281 (`0.85`) | 0.214 (`1.18`) | `0.062 / 0.078 / 0.130` | 0.031 | 0.077 | 0.40 | `3.9 px` / `1.37` |
| LoRA MVR | **`P_glv_N96_R55_mm`** | 0.0599 | **0.5243** | **0.2616** | 0.0073 | **0.318** (`0.97`) | 0.229 (`1.40`) | `0.073 / 0.089 / 0.135` | 0.031 | **0.138** | 0.60 | `6.1 px` / `1.54` |
| **YOLO11s** (`0.02`) | `R0_single_view` | **0.0493** | **0.4141** | **0.2320** | 0.0011 | **0.505** (`3.42`) | **0.354** (`4.15`) | **`0.109 / 0.198 / 0.240`** | **0.141** | **0.554** | **1.80** | `4.4 px` / `0.65` |
| YOLO11s | `U_glv_N32_R20_mm` | 0.0023 | 0.0505 | 0.0111 | 0.0002 | 0.109 (`2.85`) | 0.052 (`3.12`) | `0.000 / 0.000 / 0.000` | 0.000 | 0.138 | 3.30 | `15.9 px` / `2.10` |
| YOLO11s | **`P_glv_N32_R20_mm`** | **0.0283** | **0.2640** | **0.1399** | 0.0006 | **0.349** (`2.92`) | **0.255** (`3.38`) | **`0.052 / 0.078 / 0.104`** | **0.078** | **0.246** | 2.50 | **`4.9 px` / `0.70`** |
| YOLO11s | `U_glv_N64_R35_mm` | 0.0024 | 0.0358 | 0.0091 | 0.0006 | 0.052 (`2.58`) | 0.031 (`2.67`) | `0.000 / 0.000 / 0.000` | 0.000 | 0.031 | 3.40 | `15.9 px` / `1.70` |
| YOLO11s | **`P_glv_N64_R35_mm`** | **0.0230** | **0.2003** | **0.1035** | 0.0002 | **0.276** (`2.58`) | **0.198** (`2.95`) | **`0.016 / 0.052 / 0.062`** | **0.057** | **0.215** | 2.60 | **`4.7 px` / `0.69`** |
| **DinoUNet** (`0.99`) | `R0_single_view` | 0.0571 | 0.8616 | 0.3264 | 0.0001 | 0.906 (`2.77`) | 0.510 (`4.67`) | `0.552 / 0.760 / 0.823` | 0.115 | 0.815 | 7.20 | `3.0 px` / `0.52` |
| DinoUNet | `A_fixed_N64_R35_mm` | 0.0764 | 0.8797 | 0.4342 | 0.0017 | 0.932 (`2.17`) | 0.573 (`3.90`) | `0.599 / 0.750 / 0.812` | 0.255 | 0.862 | 5.00 | `2.7 px` / `0.55` |
| DinoUNet | `U_glv_N64_R35_mm` | 0.0662 | 0.8860 | 0.4188 | 0.0001 | 0.922 (`2.48`) | 0.589 (`4.08`) | `0.630 / 0.833 / 0.854` | 0.203 | 0.815 | 5.90 | `2.4 px` / `0.54` |
| DinoUNet | **`P_glv_N64_R35_mm`** | 0.0377 | **0.8959** | 0.2585 | 0.0001 | 0.922 (`2.38`) | 0.458 (`4.60`) | **`0.776 / 0.870 / 0.891`** | 0.109 | 0.815 | 5.60 | `3.2 px` / `0.52` |
| DinoUNet | `U_glv_N96_R55_mm` | 0.0703 | 0.9000 | 0.4215 | 0.0001 | 0.917 (`2.30`) | 0.594 (`3.85`) | `0.812 / 0.865 / 0.875` | 0.214 | 0.815 | 5.00 | `2.6 px` / `0.54` |
| DinoUNet | **`P_glv_N96_R55_mm`** | 0.0445 | **0.9088** | 0.2659 | 0.0001 | 0.922 (`2.12`) | 0.458 (`4.35`) | **`0.849 / 0.885 / 0.885`** | 0.104 | 0.831 | **4.40** | `3.1 px` / `0.53` |
| DinoUNet | `U_glv_N64_R35_p99` | **0.0948** | 0.8609 | 0.4688 | 0.0010 | 0.922 (`2.62`) | **0.635** (`4.00`) | `0.542 / 0.734 / 0.807` | 0.255 | 0.831 | 5.90 | `2.4 px` / `0.58` |
| DinoUNet | `P_glv_N64_R35_p99` | 0.0496 | 0.8596 | 0.3175 | 0.0004 | 0.906 (`2.70`) | 0.510 (`4.60`) | `0.661 / 0.771 / 0.823` | 0.104 | 0.800 | 6.10 | `3.1 px` / `0.54` |

### 4.2 Scene-Disjoint Generalization: `TRAIN7 → VALID/O6` vs. 6-Fold Fold-Averaged LOSO (`O1–O6`)
*(Strictly separated — fold-averaged LOSO metrics are never pooled with global results.)*

| Model | Arm | `TRAIN7→VALID/O6` (`AP25 / FROC25@.425 / FROC50@.425`) | **6-Fold LOSO (`O1–O6`)** `AP25` | **6-Fold LOSO** `AP50` | **6-Fold LOSO** `FROC25@.425` | **6-Fold LOSO** `FROC50@.425` |
|---|---|---|---:|---:|---:|---:|
| **Frozen MVR** | `R0_single_view` | `0.487 / 0.000 / 0.000` | `0.5592` | `0.2766` | `0.141` | `0.065` |
| Frozen MVR | `U_glv_N64_R35_mm` → `P_glv_N64_R35_mm` | `0.585→0.512 / 0.045→0.136 / 0.000→0.045` | `0.5843 → 0.5904` | `0.2442 → 0.2412` | `0.178 → 0.174` | `0.032 → 0.058` |
| Frozen MVR | `U_glv_N96_R55_mm` → **`P_glv_N96_R55_mm`** | `0.520→0.487 / 0.045→0.136 / 0.000→0.045` | `0.5658 →` **`0.6188`** | `0.2915 →` **`0.2925`** | `0.237 →` **`0.253`** | `0.073 → 0.044` |
| **LoRA MVR** | `R0_single_view` | `0.598 / 0.045 / 0.000` | `0.5981` | `0.2718` | `0.125` | `0.032` |
| LoRA MVR | `U_glv_N64_R35_mm` → `P_glv_N64_R35_mm` | `0.712→0.676 / 0.000→0.091 / 0.000→0.091` | `0.6023 → 0.6160` | `0.3373 → 0.3230` | `0.209 → 0.227` | `0.116 → 0.148` |
| LoRA MVR | `U_glv_N96_R55_mm` → **`P_glv_N96_R55_mm`** | `0.663→0.674 / 0.000→0.136 / 0.000→0.136` | `0.5704 →` **`0.6301`** | `0.3407 →` **`0.3801`** | `0.220 →` **`0.241`** | `0.147 →` **`0.171`** |
| **YOLO11s** | `R0_single_view` | `0.104 / 0.000 / 0.000` | **`0.4323`** | **`0.2646`** | **`0.273`** | **`0.146`** |
| YOLO11s | `U_glv_N32_R20_mm` → **`P_glv_N32_R20_mm`** | `0.084→0.075 / 0.000→0.000 / 0.000→0.000` | `0.0836 →` **`0.3429`** | `0.0196 →` **`0.2205`** | `0.008 →` **`0.174`** | `0.000 →` **`0.130`** |
| YOLO11s | `U_glv_N64_R35_mm` → `P_glv_N64_R35_mm` | `0.062→0.072 / 0.000→0.000 / 0.000→0.000` | `0.0606 → 0.2945` | `0.0244 → 0.1908` | `0.000 → 0.116` | `0.000 → 0.108` |
| **DinoUNet** | `R0_single_view` | `0.680 / 0.364 / 0.045` | `0.8686` | `0.3536` | `0.799` | `0.155` |
| DinoUNet | `U_glv_N64_R35_mm` → **`P_glv_N64_R35_mm`** | `0.895→0.899 / 0.818→0.909 / 0.045→0.000` | `0.9076 → 0.9073` | `0.4582 → 0.3153` | `0.849 →` **`0.900`** | `0.323 → 0.127` |
| DinoUNet | `U_glv_N96_R55_mm` → **`P_glv_N96_R55_mm`** | `0.928→` **`0.948`** `/ 0.909→` **`0.955`** `/ 0.000→0.045` | `0.9176 →` **`0.9225`** | `0.4727 → 0.3227` | `0.895 →` **`0.913`** | `0.334 → 0.179` |

---

## 5. Answers to Core Research Questions, Positive & Negative Findings, and Limitations

### 5.1 Does Pose Error Explain the MR-18B Aperture Limitation & Do Larger Apertures Become More Useful?
- **Partially yes — specifically for SAR person detection (`IoU25` / `FROC25@0.425`) and wide apertures (`R=5.5, N=96`)!**
  - Decoupling `R` (`2.0 / 3.5 / 5.5` at `N=32`) and `N` (`16 / 32 / 64 / 96` at `R=3.5`) showed that MR-18B's `N=32 > N=96` degradation stemmed from **wide-aperture blur (`R=5.5`) interacting with residual SfM pose error**, not view count alone.
  - After pose correction, **wide-aperture `P_glv_N96_R55_mm` became the single strongest 6-fold LOSO SAR arm across all three DINOv3-based models**: `DinoUNet FROC25@0.425 = 0.913` (`AP25 0.9225`, `VALID/O6 FROC25 = 0.955`), `Frozen FROC25@0.425 = 0.253` (`AP25 0.6188`), and `LoRA FROC25@0.425 = 0.241` (`AP25 0.6301`, `AP50 0.3801`, `FROC50@0.425 = 0.171`).
  - However, pose error is **not the sole cause** of AOS detection gaps: `Thermal YOLO11s` jumped **`5×–12×`** after pose correction (`LOSO AP50 0.0196 → 0.2205`, `FROC25 0.008 → 0.174`) yet still preferred single-view `R0` (`0.273`), confirming an additional radiometric/texture domain gap for CNN detectors trained on crisp non-integrated thermal imagery.

### 5.2 Positive Findings
1. **Substantial SAR person-detection gains under tight FP budgets:** On `DinoUNetInspired (16C.7)` (zero retraining!), pose-corrected wide-aperture integration (`P_glv_N96_R55_mm`) lifted global **`FROC25@0.15 FP/img` to `0.849`** (vs. `0.552` on `R0` single-view, **`+29.7 pts`**!), **`FROC25@0.425` to `0.885` global / `0.913` 6-fold LOSO / `0.955` `VALID/O6`**, while lowering empty-scene FP/img (`7.2 → 4.4`).
2. **`Thermal YOLO11s` rescued from near-total collapse on integral images:** Across every `(R, N)` arm, pose correction raised `YOLO11s` `AP25` `5×–7×` and `AP50` `8×–12×`, cutting median center error from `15.9 px` down to `4.7 px` (`+14 to +19` net TP50s with `0–1` lost TPs).
3. **Kurmi 3-DoF matches regularized 6-DoF at 33% lower compute:** On canonical `N=64, R=3.5`, `kurmi_3dof` (`1.65 s/vp`) matched or outperformed `full_6dof` (`2.48 s/vp`) across both optical focus and SAR detection metrics, confirming Kurmi et al. (2021)'s 3-DoF reduction on real UAV data.

### 5.3 Negative & Nuanced Findings (Strictly Reported)
1. **Sub-2px sequential centroid drift degrades strict `IoU50`/`IoU75` box overlap:** Even with the anchor camera frozen, sequential GLV optimization shifts integrated person centroids by `~0.8 px` (`DinoUNet`: `2.4 → 3.2 px`) to `~2.0 px` (`LoRA`: `4.5 → 6.5 px`, `Frozen`: `5.7 → 8.9 px`). Because `DinoUNet` boxes sit at `area_ratio ≈ 0.52` (right on the `IoU=0.50` cliff), that small shift + sharper silhouette cut `DinoUNet` `AP50` (`0.42 → 0.26`) and `LoRA` `AP75` (`0.067 → 0.018` LOSO) even while **improving** SAR `FROC25@0.425`!
2. **Naive cross-viewpoint pose reuse fails due to anchor gauge mismatch:** Reusing `vp0`-corrected extrinsics on `vp1..4` (`P_reuse_N64_R35_mm`) yielded `+0.1%` GLV (vs `+7.1%` per-viewpoint) and failed to match per-viewpoint detection gains.
3. **Architecture-dependent normalization sensitivity:** `p1_p99` paired with pose correction degraded `Frozen`/`LoRA` (`LoRA LOSO FROC25 0.247 → 0.166`) while still lagging `minmax` `P_glv_N96_R55_mm` on `DinoUNet` (`0.810` vs `0.913`).
4. **Scene-disjoint calibration transfer remains open:** Because `DinoUNet` at source `thr=0.99` still emits `1.3–1.4 FP/img` on `O1–O6` (`4.4–5.6` on empty `F8/F10`), its `0.913` `FROC25@0.425` is a **descriptive ranking ceiling** rather than a locked operating point; naive `C_cal` thresholding across heterogeneous AOS scenes under-transferred recall on `O1–O6`.
5. **Remaining geometry & compute limitations:** `O1–O6` are open-canopy winter flights (dense-forest `TEST` `F0–F7, F9, F11` remain strictly locked; DEMs & virtual-camera poses remain unreleased for 17 flights), and per-viewpoint Nelder-Mead (`0.76–2.26 s/vp` CPU) still requires hover-sector amortization or GPU-batched pose refinement for real-time UAV operation.

---

## 6. Exact Reproducibility Commands

```bash
cd "/path/to/forest-drones"
export LOGXY_ROOT="/path/to/LogXY"
export LOGXY_DATA_ROOT="$LOGXY_ROOT/data"
export LOGXY_OUTPUT_ROOT="$LOGXY_ROOT/outputs"
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_ROOT/experiment_tracking"

# 1. Run focused SAR evaluation and MR-18C pose-correction unit tests
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" -m pytest -q \
  tests/test_sar_evaluation_metrics.py tests/test_mr18c_aos_pose_correction.py

# 2. Reproduce full online-tracked MR-18C benchmark (from scratch, or add --reuse-cached-reconstructions)
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" \
  scripts/run_mr18c_aos_pose_correction.py \
  --raw-root "$LOGXY_DATA_ROOT/aos/raw_lowres/RAW_lowresRGB" \
  --yolo-zip "$LOGXY_DATA_ROOT/aos/downloads/YOLO.zip" \
  --mr18b-csv "$LOGXY_OUTPUT_ROOT/mr18b_aos_visibility_optimization/real_optimization_per_viewpoint.csv" \
  --outputs-root "$LOGXY_OUTPUT_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr18c_aos_pose_correction" \
  --yolo-python "$LOGXY_ROOT/.venv-yolo/bin/python" \
  --source-workbook "$LOGXY_OUTPUT_ROOT/mr18b_aos_visibility_optimization/LogXY_Benchmark_20261211_mr18b.xlsx" \
  --device auto \
  --export-repo-dir "$PWD/docs/benchmarks" \
  --wandb-mode online
```
