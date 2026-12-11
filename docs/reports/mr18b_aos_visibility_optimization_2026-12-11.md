# MR-18 Stage 18B — AOS Automatic Visibility Optimization & Downstream Detection Evaluation

**Date:** 2026-12-11  
**Roadmap ID:** `MR-18` Stage 18B (AOS optical/geometric automatic visibility optimization — Kurmi, Schedl & Bimber 2020/2021)  
**Status:** `completed_non_test_synthetic_and_real_study` (zero detector retraining; protected AOS `TEST` split `F0–F7, F9, F11` strictly excluded)  
**Hardware:** Apple MacBook Pro M4 (16 GB unified memory, PyTorch MPS; `.venv-dinov3` & `.venv-yolo`)  
**Online W&B Run:** [`cyd8akux`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/cyd8akux) (`project=logxy`, `group=mr18b_aos_visibility_optimization`; 5 structured aggregate tables + 4 native bar charts; zero raw images, datasets, checkpoints, or raw predictions uploaded; earlier aborted attempt `zolgr0wy` logged a dataclass keyword mismatch before fix)  
**Version-Controlled Benchmark Exports:**
- [`docs/benchmarks/mr18b_aos_visibility_optimization_2026-12-11.json`](../benchmarks/mr18b_aos_visibility_optimization_2026-12-11.json)
- [`docs/benchmarks/mr18b_synthetic_benchmark_2026-12-11.csv`](../benchmarks/mr18b_synthetic_benchmark_2026-12-11.csv)
- [`docs/benchmarks/mr18b_overall_detection_vs_visibility_2026-12-11.csv`](../benchmarks/mr18b_overall_detection_vs_visibility_2026-12-11.csv)
- [`docs/benchmarks/mr18b_scene_disjoint_A_vs_B_vs_C_2026-12-11.csv`](../benchmarks/mr18b_scene_disjoint_A_vs_B_vs_C_2026-12-11.csv)  
**Local Outputs (outside Git):** `$LOGXY_OUTPUT_ROOT/mr18b_aos_visibility_optimization/` (`reconstructed_images/`, 5 CSVs, `aggregate.json`, 4 visualizations under `visualizations/`, and 47-sheet cumulative workbook `LogXY_Benchmark_20261211_mr18b.xlsx`)

---

## 1. Literature Review & Mathematical Formulation

### 1.1 Kurmi, Schedl & Bimber (2020) — *Fast Automatic Visibility Optimization for Thermal Synthetic Aperture Visualization*
- **Citation:** *IEEE Geoscience and Remote Sensing Letters*, 18(5):836–840, DOI `10.1109/LGRS.2020.2987471`, arXiv [`2005.04065`](https://arxiv.org/abs/2005.04065).
- **Physical Model & Proof:** Models canopy occlusion per synthetic-aperture sample as a Bernoulli variable with density $D \in [0,1)$ across $N$ integrated views, target signal $S$ (mean $\mu_s$, variance $\sigma_s^2$), and occluders $O$ (mean $\mu_o$, variance $\sigma_o^2$). Defining visibility $V = 1 - \mathbb{E}[(X - S)^2]$ between integral image $X$ and hypothetical occlusion-free ground image $S$ yields:
  $$V = 1 - \left(D^2 + \frac{D(1-D)}{N}\right)\left(\sigma_s^2 + (\mu_o - \mu_s)^2\right) - \frac{D}{N}\sigma_o^2$$
- **Key Theoretical Result:** For a fixed flight ($D, N, \mu_s, \mu_o, \sigma_o^2$ constant), changing the planar Synthetic Focal Plane (SFP) parameters $(d, \theta, \phi)$ alters only the focused target variance $\sigma_s^2$, hence $V(d,\theta,\phi) \propto \operatorname{Var}[X]$ (**Gray Level Variance, GLV**). Classical gradient/Laplacian/wavelet focus measures are corrupted by structured foliage bokeh, whereas GLV remains occlusion-invariant and locally convex, enabling **Sequential Quadratic Programming (`SLSQP`)** when bounds are known (or Scatter Search globally).

### 1.2 Kurmi, Schedl & Bimber (2021) — *Pose Error Reduction for Focus Enhancement in Thermal Synthetic Aperture Visualization*
- **Citation:** *IEEE Geoscience and Remote Sensing Letters*, 19:1–5, DOI `10.1109/LGRS.2021.3051718`, arXiv [`2012.08606`](https://arxiv.org/abs/2012.08606).
- **Relevant Objective Extension:** When comparing integral images with varying sample counts $N$, occlusion contrast drops proportionally to $N$, so the authors normalize visibility as **$N \cdot \operatorname{Var}[X]$** (used here for our aperture/view-count sweep; per-image 3-DoF/6-DoF pose error reduction is deliberately deferred to a separate stage per instructions).

---

## 2. Geometry, `F0` Split-Isolation & Renderer Compatibility Audit

1. **Critical `F0` Protected-TEST Verification:** Comparing `JKU-ICG/AOS` (`AOS for Own Projects/LFR/data/F0/poses/poses.json`: `382` frames starting `20191004_091652.tiff`) against local `RAW_lowresRGB/F0/poses/thermal_poses.json` (`411` frames starting `20191004_091502.tiff`) and `Integral Images/data/SARAOS_thermal/AOS/TEST/F0` confirmed that **`F0` IS our protected `TEST/F0` scene**. Accordingly, **`F0` and all 10 `TEST` scenes (`F0–F7, F9, F11`) were strictly excluded** and blocked by `assert_non_test_scene(...)`.
2. **Official `LFR_SIMPLE` Compatibility & License Gate:** Inspecting `JKU-ICG/AOS` (`LICENSE.txt`, `LFR_SIMPLE/setup_Unix.py`, `AOS.cpp`, `deferred_project_image.fs.glsl`) confirmed:
   - `JKU-ICG/AOS` carries a **non-commercial research/evaluation license** (prohibiting commercial reuse).
   - `LFR_SIMPLE` compiles a Linux/OpenGL Cython extension linking `glfw3` and `libassimp.so.5` (not macOS/MPS native).
   - Mathematically, its planar mode (`zero_plane.obj`) is pure pinhole ray-plane projective sampling (`sum / count`) over calibrated poses `M3x4` and rectified intrinsics `fFactor = 0.95` (`fx = fy = 512 / 0.95`, `fov = 50.815436°`, verified in `_rectification/src/undistort.cpp`).
3. **Portable Clean-Room Planar Renderer & Verified Non-TEST Geometry (`TRAIN + VALID`):**
   - Implemented [`src/forestpersons/aos_visibility.py`](../../src/forestpersons/aos_visibility.py) (`PlanarAOSRenderer`, pure PyTorch `F.grid_sample`, CPU / MPS / CUDA compatible, zero OpenGL or non-commercial code copying).
   - Audited all 8 `TRAIN + VALID` scenes (`O1–O5, O6, F8, F10`) in local `RAW_lowresRGB`:
     - `O1–O6` are nearly flat open-field planes in COLMAP (`points3D.txt` median plane residual `0.03–0.08` units at `z ≈ 7.06–8.35`, cameras on `z ≈ 0` looking along `+z`); forested `F8`/`F10` have volumetric canopy residuals (`0.61–1.32`).
     - Against the released `Integral Images` `fpH0.00_rx0.0_ry0.0` PNGs, our `origin` virtual camera matched `O1`, `O2`, `O6` at **`0.0 px` shift (`NCC = +0.865, +0.885, +0.729`)**, whereas `O3–O5, F8, F10` had unreleased virtual-camera offsets (`shift 19–151 px`), confirming official virtual-camera poses and DEMs remain missing for general reproduction of `Zenodo 6382373`.
     - **Exact Assumption-Free Solution for `TRAIN + VALID`:** Verified `1:1` pixel identity (`NCC = +0.9994 to +0.9999`, **`shift = (+0.00, +0.00) px`** across all 8 scenes) between `RAW_lowresRGB/{sc}/thermal_rect_meanAdj/{stem}.tiff` and `YOLO.zip/SARAOS/img/{split}/{sc}/orig_{stem}_rot000.png` + `.txt`. Setting the virtual camera to real calibrated central camera poses `M_{i_ref}` (`H_{i_ref -> v} = I`, matching `LFR_SIMPLE/sample.py`) yields **40 exact-coordinate real viewpoints (`5` per scene: `30` positive / `192` GT people + `10` empty controls)** with zero assumed camera parameters and zero label-transfer error.
4. **Optimizer Choice Note:** `optuna` is not installed in `.venv-dinov3` (preserving our no-unnecessary-install policy); deterministic coarse-to-fine grid search + exact paper `scipy.optimize.minimize(..., method="SLSQP")` solves the smooth 3D `(d, tx, ty)` objective cleanly without TPE overhead.

---

## 3. Controlled Synthetic 3D Occluded Light-Field Reproduction (`24` Runs)

Synthetic `5×5` thermal light field (`128×128`, `d_true = 8.0`, `tx_true = +12.0°`, `ty_true = -8.0°`, 3-layer volumetric canopy at `z ∈ [2.5, 3.5, 4.5]`, `D ∈ {0.0, 0.40, 0.65, 0.80}`):

| Occlusion `D` | Metric (`grid_plus_slsqp`) | `d_est` (`|Δd|`) | `tx_est°` (`|Δtx|`) | `ty_est°` (`|Δty|`) | Evals | Outcome |
|---:|---|---:|---:|---:|---:|---|
| `0.00` | **GLV (`Var[X]`)** | `7.93` (`0.07`) | `+8.80°` (`3.20°`) | `-7.45°` (`0.55°`) | 207 | Accurate ground plane |
| `0.00` | Tenengrad / Laplacian | `7.99 / 8.02` (`0.01–0.02`) | `+12.18° / +11.84°` | `-8.35° / -7.38°` | 388 / 208 | Both work without occlusion |
| `0.40` | **GLV (`Var[X]`)** | **`7.90` (`0.10`)** | `+14.16°` (`2.16°`) | `-10.56°` (`2.56°`) | 356 | **Occlusion-invariant** |
| `0.40` | Laplacian Variance | `7.47` (`0.53`) | `+0.05°` (**`11.95°`**) | `+0.03°` (**`8.03°`**) | 203 | **Failed tilt recovery** |
| `0.65` | **GLV (`Var[X]`)** | **`7.86` (`0.14`)** | `+13.50°` (`1.50°`) | `-11.43°` (`3.43°`) | 233 | **Occlusion-invariant** |
| `0.65` | Laplacian Variance | `7.48` (`0.52`) | `-0.01°` (**`12.01°`**) | `-0.03°` (**`7.97°`**) | 257 | **Failed tilt recovery** |
| `0.80` | **GLV (`Var[X]`)** | **`7.92` (`0.08`)** | **`+12.19°` (`0.19°`)** | **`-9.82°` (`1.82°`)** | 319 | **Best under 80% occlusion** |
| `0.80` | Tenengrad | `7.86` (`0.14`) | `+17.43°` (**`5.43°`**) | `-8.24°` (`0.24°`) | 340 | Degraded tilt at `D=0.80` |
| `0.80` | Laplacian Variance | `7.48` (`0.52`) | `+0.04°` (**`11.96°`**) | `-0.02°` (**`7.98°`**) | 264 | **Failed tilt recovery** |

This cleanly reproduces Kurmi et al. (2020): GLV tracks the true tilted ground plane even under **80% volumetric occlusion**, whereas Laplacian variance collapses as soon as occlusion is introduced and Tenengrad degrades at `D = 0.80`.

---

## 4. Real `TRAIN + VALID` Detection-Oriented Evaluation (`40` Viewpoints, `192` GT People)

### 4.1 Overall 40-Viewpoint Comparison Across All 4 Fixed Thermal Detectors (Zero Retraining)
*(Image-formation overhead on MPS: `R0 = 0.13 ms`, `B5 (N=16) = 53.3 ms`, `A_fixed (N=64) = 209.0 ms`, `B_glv_opt` Grid+SLSQP = `20.33 s/viewpoint`. Detector latency: `Frozen 168.6 ms`, `LoRA 168.6 ms`, `YOLO11s 32.0 ms`, `DinoUNet 24.3 ms`.)*

| Model (Thr) | Candidate Arm | Mean `GLV` | Mean `N·Var` | `AP` | `AP50` | `AP75` | `AR@100` | `Recall` | `R_small` | `FP/img` | `EmpFP` | `FROC50@0.425` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frozen MVR** (`0.61`) | `R0_single_view` (`N=1`) | 0.002810 | 0.00281 | 0.0715 | 0.2574 | 0.0143 | 0.2214 | 0.1667 | 0.046 | 1.125 | **0.10** | 0.0313 |
| Frozen MVR | `A_fixed_ref` (`N=64`) | 0.001309 | 0.08376 | 0.0256 | 0.0944 | 0.0068 | 0.1359 | 0.0938 | 0.015 | 1.600 | 0.60 | 0.0000 |
| Frozen MVR | **`B_glv_opt`** (`N=64`) | 0.001448 | 0.09266 | **0.0655** | 0.2264 | 0.0183 | 0.2172 | 0.1823 | 0.031 | 1.100 | 0.30 | **0.0365** |
| Frozen MVR | **`B2_glv_small_ap_N32`** | 0.001839 | 0.05884 | **0.0819** | **0.2867** | 0.0210 | **0.2307** | **0.2135** | **0.046** | **1.025** | 0.60 | 0.0313 |
| Frozen MVR | `B3_glv_wide_ap_N96` | 0.000997 | **0.09574** | 0.0617 | 0.2343 | 0.0205 | 0.2042 | 0.1615 | 0.015 | 1.075 | 0.60 | 0.0208 |
| Frozen MVR | `B4_glv_opt_p1p99` | 0.001448 | 0.09266 | 0.0542 | 0.1722 | **0.0228** | 0.2125 | 0.1146 | 0.015 | 1.125 | 0.70 | 0.0104 |
| **LoRA MVR** (`0.58`) | `R0_single_view` (`N=1`) | 0.002810 | 0.00281 | 0.0769 | 0.2806 | 0.0141 | 0.2073 | 0.2396 | **0.062** | 1.350 | 0.40 | 0.0156 |
| LoRA MVR | `A_fixed_ref` (`N=64`) | 0.001309 | 0.08376 | 0.0332 | 0.1294 | 0.0096 | 0.1313 | 0.2031 | 0.046 | 1.550 | 0.40 | **0.0417** |
| LoRA MVR | **`B_glv_opt`** (`N=64`) | 0.001448 | 0.09266 | **0.0809** | 0.2792 | 0.0241 | 0.2203 | **0.2604** | 0.031 | 1.225 | 0.50 | 0.0313 |
| LoRA MVR | **`B2_glv_small_ap_N32`** | 0.001839 | 0.05884 | **0.0904** | **0.2886** | **0.0287** | **0.2370** | 0.2552 | 0.031 | **1.175** | 0.50 | 0.0156 |
| LoRA MVR | `B3_glv_wide_ap_N96` | 0.000997 | **0.09574** | 0.0712 | 0.2513 | 0.0201 | 0.2083 | 0.2344 | 0.015 | 1.275 | 0.50 | 0.0260 |
| LoRA MVR | `B4_glv_opt_p1p99` | 0.001448 | 0.09266 | 0.0705 | 0.2109 | 0.0196 | 0.2193 | 0.2135 | 0.031 | 1.375 | 0.40 | 0.0208 |
| **YOLO11s** (`0.02`) | `R0_single_view` (`N=1`) | 0.002810 | 0.00281 | **0.0174** | **0.1284** | 0.0001 | **0.0589** | **0.1302** | **0.123** | **0.875** | **0.10** | **0.0469** |
| YOLO11s | `A_fixed_ref` (`N=64`) | 0.001309 | 0.08376 | 0.0013 | 0.0058 | 0.0007 | 0.0240 | 0.0104 | 0.031 | 1.300 | 2.80 | 0.0000 |
| YOLO11s | `B_glv_opt` (`N=64`) | 0.001448 | 0.09266 | 0.0020 | 0.0094 | **0.0008** | 0.0286 | 0.0156 | 0.015 | 1.275 | 3.20 | 0.0000 |
| YOLO11s | `B5_fixed_compact_N16` | **0.001857** | 0.02971 | 0.0048 | 0.0219 | 0.0000 | 0.0208 | 0.0417 | 0.062 | 1.350 | 3.20 | 0.0104 |
| **DinoUNet 16C.7** | `R0_single_view` (`N=1`) | 0.002810 | 0.00281 | 0.0360 | 0.2333 | 0.0010 | 0.0745 | 0.4063 | 0.569 | 5.000 | 6.80 | 0.0990 |
| DinoUNet 16C.7 | `A_fixed_ref` (`N=64`) | 0.001309 | 0.08376 | 0.0778 | 0.4702 | 0.0014 | 0.1474 | 0.6302 | **0.723** | **3.725** | 5.50 | 0.2604 |
| DinoUNet 16C.7 | `B_glv_opt` (`minmax`) | 0.001448 | 0.09266 | 0.0552 | 0.3469 | 0.0005 | 0.1083 | 0.5208 | 0.585 | 4.350 | 5.90 | 0.1510 |
| DinoUNet 16C.7 | **`B4_glv_opt_p1p99`** | 0.001448 | 0.09266 | **0.1085** | **0.5152** | **0.0025** | **0.1943** | **0.6719** | **0.723** | 3.925 | 6.10 | **0.2760** |

*Contextual 8-scene official released `fpH0.00_rx0.0_ry0.0` reference (`42` GT people, separate virtual camera): `Frozen AP 0.0822`, `LoRA AP 0.0993`, `YOLO11s AP 0.0012`, `DinoUNet AP 0.0409`.*

### 4.2 Scene-Disjoint Comparison: `A_fixed_ref` vs. `B_glv_opt` vs. `C_det_opt` (Calibration-Only Selection)

| Model | Protocol | `A_fixed_ref` (`AP / AP75 / R / FP / FROC50`) | `B_glv_opt` (`AP / AP75 / R / FP / FROC50`) | `C_det_opt` Selected (Cal-Only) | `C_det_opt` (`AP / AP75 / R / FP / FROC50`) |
|---|---|---|---|---|---|
| **Frozen MVR** | `TRAIN7 → VALID/O6` | `0.012 / 0.006 / 0.091 / 3.00 / 0.000` | `0.082 / 0.000 / 0.318 / 1.60 / 0.000` | `B2_glv_small_ap_N32` | **`0.086 / 0.013 / 0.318 / 1.40 / 0.000`** |
| **Frozen MVR** | **6-fold LOSO (`O1–O6`)** | `0.051 / 0.015 / 0.100 / 1.93 / 0.012` | **`0.100 / 0.039 / 0.205 / 1.37 / 0.076`** | `B2_glv_small_ap_N32` | **`0.122 / 0.049 / 0.228 / 1.17 / 0.106`** |
| **LoRA MVR** | `TRAIN7 → VALID/O6` | `0.037 / 0.000 / 0.364 / 2.20 / 0.000` | **`0.158 / 0.007 / 0.545 / 1.20 / 0.000`** | `B2_glv_small_ap_N32` | `0.154 / 0.006 / 0.455 / 1.00 / 0.000` |
| **LoRA MVR** | **6-fold LOSO (`O1–O6`)** | `0.063 / 0.022 / 0.269 / 1.93 / 0.018` | **`0.132 / 0.065 / 0.319 / 1.47 / 0.150`** | `B2_glv_small_ap_N32` | **`0.142 / 0.068 / 0.312 / 1.40 / 0.135`** |
| **YOLO11s** | **6-fold LOSO (`O1–O6`)** | `0.005 / 0.005 / 0.014 / 0.80 / 0.008` | **`0.011 / 0.005 / 0.017 / 0.63 / 0.013`** | `B2` / `B5` | `0.006 / 0.000 / 0.019 / 0.70 / 0.022` |
| **DinoUNet 16C.7** | **6-fold LOSO (`O1–O6`)** | `0.090 / 0.003 / 0.626 / 3.13 / 0.313` | `0.063 / 0.001 / 0.508 / 3.83 / 0.184` | **`B4_glv_opt_p1p99`** | **`0.129 / 0.005 / 0.651 / 3.20 / 0.317`** |

---

## 5. Positive Findings, Negative Findings, Blockers & Next Steps

### Positive Findings
1. **Automatic GLV focal-plane optimization decisively beats fixed planar integration for DINOv3 Full-MVR detectors:** At identical `(R_ap=3.5, N=64, minmax)`, replacing fixed COLMAP depth/zero-tilt with Kurmi et al. (2020) GLV `(d*, tx*, ty*)` more than **doubled** 6-fold LOSO `AP` (`Frozen 0.051 → 0.100`, `LoRA 0.063 → 0.132`), boosted `AP75` **`2.57×–2.89×`**, cut `FP/image` by `24–29%`, and lifted `FROC50@0.425` **`6.5×–8.5×`**.
2. **Detector-oriented optical selection (`C_det_opt`) transfers cleanly across unseen scenes:** On 6-fold LOSO, calibration-selected `B2_glv_small_ap_N32` (`Frozen AP 0.122`, `LoRA AP 0.142`, beating even single-view `R0`!) and `B4_glv_opt_p1p99` (`DinoUNet AP 0.129`, `Recall 0.651`) consistently improved over fixed baselines.

### Negative & Nuanced Findings (Optical Visibility ≠ Universal Detector Improvement)
1. **GLV and `N·Var[X]` do NOT monotonically predict downstream detector `AP` across aperture/normalization choices:** Across the 6 integral configurations, `r(GLV, AP)` was only `+0.19` (`Frozen`), `+0.26` (`LoRA`), and **`-0.25` (`DinoUNet`)**; maximizing `N·Var[X]` chose `B3_glv_wide_ap_N96` (`r = +0.04` to `+0.09` for MVR, `-0.94` for YOLO), whereas DINOv3 Full-MVR preferred the sharper `N=32` aperture `B2` (less residual pose blur!).
2. **Normalization interaction hurt `DinoUNetInspired` under pure `minmax` GLV (`AP 0.078 → 0.055`, `-29%`):** Sharper GLV focus spikes elevate the global peak intensity and compress cooler person silhouettes unless paired with `p1_p99` normalization (`B4`, restoring `AP` to `0.109` / LOSO `0.129`).
3. **High optimization latency:** `Grid + SLSQP` GLV optimization takes **`~20.3 s/viewpoint`** on M4 MPS (`~100×` slower than a single `N=64` render at `209 ms`), requiring amortization per hover sector or CUDA acceleration for operational UAV deployment.
4. **Remaining geometry blockers & caveats:** Official virtual-camera poses for `O3–O5, F8, F10` and DEM meshes for forested scenes remain unreleased; `O1–O6` are open-canopy winter flights while dense-forest `TEST` (`F0–F7`) remains locked.

### Recommended Next Step
Review MR-18 Stage 18B findings first; do **not** start the separate per-view camera pose error reduction stage (`10.1109/LGRS.2021.3051718`) until reviewed. Notice that `B2 (N=32)` outperforming `B3 (N=96)` on `Frozen`/`LoRA` provides concrete quantitative motivation for a future bounded pose-error-reduction study (wider apertures accumulate residual SfM pose blur!) once authorized.

---

## 6. Exact Reproducibility Commands

```bash
cd "/path/to/forest-drones"
export LOGXY_ROOT="/path/to/LogXY"
export LOGXY_DATA_ROOT="$LOGXY_ROOT/data"
export LOGXY_OUTPUT_ROOT="$LOGXY_ROOT/outputs"
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_ROOT/experiment_tracking"

# 1. Run focused MR-18B unit tests
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" -m pytest -q tests/test_mr18b_aos_visibility.py

# 2. Reproduce full online-tracked MR-18 Stage 18B benchmark
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" \
  scripts/run_mr18b_aos_visibility_optimization.py \
  --raw-root "$LOGXY_DATA_ROOT/aos/raw_lowres/RAW_lowresRGB" \
  --integral-root "$LOGXY_DATA_ROOT/aos/integral_images/Integral Images/data/SARAOS_thermal/AOS" \
  --yolo-zip "$LOGXY_DATA_ROOT/aos/downloads/YOLO.zip" \
  --outputs-root "$LOGXY_OUTPUT_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr18b_aos_visibility_optimization" \
  --yolo-python "$LOGXY_ROOT/.venv-yolo/bin/python" \
  --source-workbook "$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0/LogXY_Benchmark_20261211_mr03_w0.xlsx" \
  --viewpoints-per-scene 5 \
  --device auto
```
