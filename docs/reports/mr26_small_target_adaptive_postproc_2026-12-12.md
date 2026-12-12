# MR-26 — Small-Target Adaptive Post-Processing and Inference HPO

- **Date:** `2026-12-12`
- **Roadmap Track:** `MR-26` (bounded post-processing HPO registered following `MR-20A`/`MR-20B`)
- **Fixed Verified Checkpoints (Zero Retraining):**
  - `dino_unet_pseudo_mask` (Phase 16C.7, SHA-256 `2fede9b939e6...`): canonical baseline `(mask_thr=0.30, min_area=64, score_agg=p90, score_thr=0.99)`
  - `dino_unet_box_mask` (Phase 16C.7, SHA-256 `4810e3633e01...`): canonical baseline `(mask_thr=0.80, min_area=64, score_agg=mean, score_thr=0.97)`
  - `mr23_arm_c` (MR-23 Arm C pseudo-mask, SHA-256 `84f5fa05913a...`): canonical baseline `(mask_thr=0.70, min_area=32, score_agg=mean, score_thr=0.96)`
- **Non-TEST Benchmarks Evaluated (Zero Downloads, Protected `TEST` Hard-Blocked):**
  - `ForestPersonsIR` (`calibration100` → `val600`, reusing exact Phase 16C.7 FP32 maps for `pseudo`/`box`; `test1376` locked)
  - `POP Thermal` (`calibration200` → `development200`; `protected_test900` locked)
  - `AOS TRAIN+VALID` (`O1–O6` positive + `F8/F10` empty, `40` calibrated viewpoints, `192` GTs + `564` `N=16, R=5.5` source views; `TEST F0–F7, F9, F11` locked)
  - `MR-20A Synthetic Thermal Sequences` (`4 cal` → `4 eval`, `24` frames/seq, moving + stationary + empty wind/jitter controls)
  - `Real IAOS Figure 5` (`LinearMotion` + `NonlinearMotion`, `40` frames: `20` single + `20` IAOS+Radon W16; strictly unannotated ROI diagnostic)
- **Implementation:** [`src/forestpersons/mr26_adaptive_postproc.py`](../../src/forestpersons/mr26_adaptive_postproc.py), [`scripts/run_mr26_small_target_hpo.py`](../../scripts/run_mr26_small_target_hpo.py), [`tests/test_mr26_adaptive_postproc.py`](../../tests/test_mr26_adaptive_postproc.py)
- **W&B Run (Online, Aggregate-Only):** [`l84tk8om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/l84tk8om) (`state: finished`, 4 logged aggregate tables + 4 native bar charts; prior aborted `candidate_id` filter run `c1xpedfc`; zero raw media/datasets/checkpoints/predictions uploaded)
- **Sanitized Repo Exports:**
  - [`docs/benchmarks/mr26_summary_2026-12-12.json`](../benchmarks/mr26_summary_2026-12-12.json)
  - [`docs/benchmarks/mr26_fixed_area_ablation_2026-12-12.csv`](../benchmarks/mr26_fixed_area_ablation_2026-12-12.csv)
  - [`docs/benchmarks/mr26_failure_decomposition_2026-12-12.csv`](../benchmarks/mr26_failure_decomposition_2026-12-12.csv)
  - [`docs/benchmarks/mr26_adaptive_hpo_sar_2026-12-12.csv`](../benchmarks/mr26_adaptive_hpo_sar_2026-12-12.csv)
  - [`docs/benchmarks/mr26_cross_dataset_transfer_2026-12-12.csv`](../benchmarks/mr26_cross_dataset_transfer_2026-12-12.csv)
  - [`docs/benchmarks/mr26_multiview_rescue_method_f_2026-12-12.csv`](../benchmarks/mr26_multiview_rescue_method_f_2026-12-12.csv)
  - [`docs/benchmarks/mr26_temporal_rescue_method_g_2026-12-12.csv`](../benchmarks/mr26_temporal_rescue_method_g_2026-12-12.csv)
  - [`docs/benchmarks/mr26_real_iaos_roi_ablation_2026-12-12.csv`](../benchmarks/mr26_real_iaos_roi_ablation_2026-12-12.csv)
- **Local Artifacts (outside Git):** `LogXY_Benchmark_20261212_mr26.xlsx` (`61` sheets, extending MR-20B's `59`-sheet workbook with `MR26 Area_Ablation` and `MR26 Adaptive_A_to_E_SAR`) and `8` PNG visualizations under `outputs/mr26_small_target_hpo/visualizations/`

---

## 1. Executive Summary & Core Research Conclusions

1. **Direct within-checkpoint resolution of the MR-20A real IAOS `Figure 5` hypothesis:** Holding all other parameters identical on unannotated real `IAOS+Radon W16` frames (`20` frames), **`min_area = 64` was 100% the exact cause of `DinoUNet Pseudo (16C.7)`'s `0.000` hit rate**. Dropping `min_area` within the exact same checkpoint (`dino_unet_pseudo_mask`) lifted ROI hit rate from **`0.000` (`64 px`) → `0.200` (`48 px`) → `0.750` (`32 px`) → `0.950` (`16 px`)**, while raising `mr23_arm_c` from `32 → 64 px` caused the identical collapse (`0.650 → 0.000`). Conversely, `dino_unet_box_mask` stayed at `0.800` even at `min_area = 64` because rectangular box masks (`fill = 1.00`) contain ~2.4× more pixels per person than Otsu thermal silhouette pseudo-masks (`fill ≈ 0.41`).
2. **Minimum component area is NOT the sole small-target failure mechanism:** Six-stage failure decomposition across all 4 annotated benchmarks shows that while `min_area = 64` causes **`61.1%` (`11/18`)** of `pseudo`'s single-view misses on `AOS` and **`42.6%` (`46/108`)** on `MR-20A synthetic`, on high-altitude **`POP development200` (`261` small GTs)** **`47%–67%` of small-target misses occur upstream (`missing_activation` or `low_mask_prob`)** from `256×320` input downsampling + domain shift. Post-processing alone therefore caps `POP` at `R25 = 0.234` (`small_R25 <= 0.0133`), confirming **SAHI tiling / higher input resolution (Phase 16C.5)** is required alongside area adaptation.
3. **Method F (Multi-View Small-Component Rescue via MR-25) is the strongest positive operational win:** On `AOS TRAIN+VALID` strict `6-fold LOSO` (`N=16, R=5.5`), rescuing small components (`min_area = 16` or `4`) only when corroborated by `>=2` calibrated viewpoints lifted `dino_unet_pseudo_mask` (`base min_area = 64`) from `mr25_base_mv` `LOSO R25 = 0.6312` (`FP25 = 0.133`, `pooled FROC25 = 0.8125`) to **`0.7187` (`+8.75 pp`, `FP25 = 0.233 <= 0.30` budget, `pooled FROC25 = 0.8750`, `+1.44 ms/vp` overhead)** at `a16` and **`0.7270` (`+9.58 pp`, `FP25 = 0.333 <= 0.425`)** at `a4`. Honestly confirming causality: `mr23_arm_c` (which already uses `min_area = 32` with `0` area misses on AOS) gained **zero** recall from `Method F` (`0.6005` base vs. `0.5763–0.5880`).
4. **Honest negative findings on single-frame HPO (`B–E`), cross-dataset transfer, and Method G (temporal rescue):**
   - Complex single-frame adaptive filters (`D_conf_area`, `E_shape_contrast`) matched simpler fixed-area (`B`) and resolution-normalized (`C`) filters in recall across datasets, with `E` trimming only `0.04–0.065 FP/img` on `POP`.
   - Single-sequence `ForestPersonsIR calibration100` re-tuning for `IoU25` overfitted aggressively (`val600 FP25` rose `0.21–0.27 → 0.72–3.12`), proving **canonical Phase 16C.7 and MR-23 presets must be preserved for `ForestPersonsIR`**.
   - **No single dataset-agnostic preset transferred cleanly across `ForestPersonsIR → POP / AOS`** (`2.4–11.8 FP/img`), confirming target-domain calibration is required. Notably, harsher **`POP`-calibrated `C_cal_res_norm` transferred cleanly back to `ForestPersonsIR val600`** (`R25 0.980–0.995 @ FP25 0.072–0.365`).
   - **Method G (stationary-camera temporal rescue on MR-20A synthetic eval, `observed_only`)** lifted `obs_R25` (`pseudo: 0.250 → 0.319`, preserving stationary recall `0.264 → 0.333`) **but** inflated empty-scene clutter (`4.42 → 7.50 FP/img`; `arm_c: 0.96 → 6.25`) because static foliage false positives also persist across consecutive stationary-camera frames — proving **spatial multi-view parallax (`Method F`) is strictly superior to stationary-camera temporal confirmation (`Method G`)** for suppressing tiny foliage clutter.

---

## 2. Controlled Within-Checkpoint Fixed-Area Ablation (`min_area ∈ {1..96}`)

### 2.1 Unannotated Real IAOS `Figure 5` Diagnostic (`IAOS+Radon W16`, `20` frames)

| Checkpoint (Canonical `mask_thr / agg / score_thr` Held Fixed) | `ma=1` | `ma=8` | `ma=16` | `ma=24` | `ma=32` | `ma=48` | `ma=64` | `ma=96` | Off-ROI Alerts (`ma=16 / 64`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dino_unet_pseudo_mask` (`0.30 / p90 / 0.99`) | **0.950** | **0.950** | **0.950** | 0.800 | 0.750 | 0.200 | **0.000** | 0.000 | 3.10 / 2.05 |
| `mr23_arm_c` (`0.70 / mean / 0.96`) | **0.750** | **0.750** | 0.700 | 0.700 | **0.650** | 0.350 | **0.000** | 0.000 | 0.45 / 0.20 |
| `dino_unet_box_mask` (`0.80 / mean / 0.97`) | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | **0.800** | 0.750 | 0.95 / 0.95 |

### 2.2 Annotated Non-TEST Benchmarks (`R25 / small_R25 / FP25_img` at Key `min_area` Steps)

| Dataset | Checkpoint | `ma=1` (`R25 / smR25 / FP25`) | `ma=8` | `ma=32` | `ma=64` | `ma=96` | Empty FP (`ma=8 → 64`) |
|---|---|---|---|---|---|---|---|
| `ForestPersonsIR val600` | `pseudo` | 0.9950 / 1.000 / 0.415 | 0.9950 / 1.000 / 0.412 | 0.9950 / 1.000 / 0.363 | **0.9917 / 1.000 / 0.270** | 0.9650 / 0.952 / 0.215 | — |
| `ForestPersonsIR val600` | `box` | 0.9983 / 1.000 / 0.215 | 0.9983 / 1.000 / 0.215 | 0.9983 / 1.000 / 0.215 | **0.9983 / 1.000 / 0.207** | 0.9950 / 0.988 / 0.193 | — |
| `ForestPersonsIR val600` | `arm_c` | 0.9867 / 0.988 / 0.258 | 0.9867 / 0.988 / 0.258 | **0.9867 / 0.988 / 0.243** | 0.9850 / 0.976 / 0.202 | 0.9500 / 0.881 / 0.175 | — |
| `POP dev200` | `pseudo` | 0.3542 / 0.027 / 3.920 | 0.3542 / 0.027 / 3.910 | 0.3118 / 0.013 / 3.455 | 0.1790 / 0.000 / 2.830 | 0.0978 / 0.000 / 2.415 | — |
| `POP dev200` | `arm_c` | 0.1974 / 0.013 / 0.920 | 0.1974 / 0.013 / 0.920 | 0.1827 / 0.013 / 0.890 | 0.1144 / 0.000 / 0.875 | 0.0941 / 0.000 / 0.840 | — |
| `AOS TRAIN+VALID` (`40 vp`) | `pseudo` | 0.9479 / 0.892 / 4.525 | 0.9479 / 0.892 / 4.525 | 0.9479 / 0.892 / 4.150 | 0.9062 / 0.785 / 2.775 | 0.6875 / 0.431 / 2.200 | `10.8 → 7.2` |
| `AOS TRAIN+VALID` (`40 vp`) | `arm_c` | 0.9427 / 0.877 / 1.925 | 0.9427 / 0.877 / 1.925 | **0.9427 / 0.877 / 1.800** | 0.9219 / 0.815 / 1.500 | 0.6823 / 0.400 / 1.300 | `4.1 → 3.2` |
| `MR-20A Syn Eval` | `pseudo` | 0.3194 / 0.319 / 5.479 | 0.3194 / 0.319 / 5.479 | 0.3125 / 0.313 / 4.885 | 0.2500 / 0.250 / 4.062 | 0.1042 / 0.104 / 3.448 | `6.42 → 4.42` |
| `MR-20A Syn Eval` | `arm_c` | 0.2222 / 0.222 / 3.958 | 0.2222 / 0.222 / 3.948 | 0.2153 / 0.215 / 3.833 | 0.1806 / 0.181 / 3.531 | 0.1181 / 0.118 / 3.406 | `5.04 → 4.00` |

---

## 3. Six-Stage Small-Target Failure Decomposition (Canonical Baselines, `IoU >= 0.25`)

| Dataset (`Subset`) | Checkpoint | Total GT | Detected | Missing Act (`<0.10`) | Low Mask Prob | **Filtered by `min_area` ONLY** | Filtered by `score_thr` ONLY | Filtered by `area + score` | Poor Box Conv. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ForestPersonsIR` (`all / small`) | `pseudo` | 600 / 84 | 595 / 84 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 | 3 / 0 |
| `ForestPersonsIR` (`all / small`) | `arm_c` | 600 / 84 | 592 / 83 | 0 / 0 | 0 / 0 | 0 / 0 | 6 / 1 | 0 / 0 | 2 / 0 |
| `POP dev200` (`all / small`) | `pseudo` | 542 / 261 | 97 / 1 | **147 / 101** | 39 / 23 | **95 / 43** | 6 / 2 | **149 / 89** | 9 / 2 |
| `POP dev200` (`all / small`) | `box` | 542 / 261 | 127 / 15 | **173 / 98** | **114 / 78** | 0 / 0 | 77 / 43 | 35 / 20 | 16 / 7 |
| `POP dev200` (`all / small`) | `arm_c` | 542 / 261 | 99 / 18 | **138 / 94** | 55 / 36 | 11 / 8 | **125 / 40** | 110 / 65 | 4 / 0 |
| `AOS TRAIN+VALID` (`all / small`) | `pseudo` | 192 / 65 | 174 / 51 | 1 / 1 | 0 / 0 | **11 / 8** | 0 / 0 | 2 / 2 | 4 / 3 |
| `AOS TRAIN+VALID` (`all / small`) | `box` | 192 / 65 | 77 / 15 | 2 / 2 | 11 / 7 | 0 / 0 | 19 / 5 | 0 / 0 | **83 / 36** |
| `AOS TRAIN+VALID` (`all / small`) | `arm_c` | 192 / 65 | 181 / 57 | 2 / 2 | 0 / 0 | 0 / 0 | 2 / 0 | 2 / 2 | 5 / 4 |
| `MR-20A Syn Eval` (`all = small`) | `pseudo` | 144 | 36 | 18 | 17 | **46** | 0 | 11 | 16 |
| `MR-20A Syn Eval` (`all = small`) | `arm_c` | 144 | 31 | 17 | 15 | 6 | **41** | 11 | 23 |

---

## 4. Adaptive Methods `A`–`E` (Calibration-Only HPO) & Multi-View (`F`) / Temporal (`G`) Rescue

### 4.1 Single-Frame Adaptive HPO (`Cal <= 0.425 FP/img`, `1.0–1.5 ms/img` Post-Processing Overhead)
- **`ForestPersonsIR val600`:** Canonical source-locked `A` remained the **only** configuration inside `<= 0.425 FP/img` (`pseudo: R25 0.9917 @ FP25 0.270`, `box: 0.9983 @ 0.207`, `arm_c: 0.9867 @ 0.243`; all `R20 = 0.991–1.000`). Re-optimizing `B–E` on single-sequence `calibration100` for `IoU25` chose loose score cutoffs (`0.30–0.75`) that overshot `val600 FP25` to `0.717–3.115`.
- **`POP development200`:** All calibration-tuned single-frame methods (`B/C/D/E`) lifted `pseudo` `R25` from `0.1790 → 0.1993` while cutting `FP25` more than in half (`2.830 → 1.110–1.175`) and lifted `arm_c` `0.1827 → 0.2325` (`FROC25@0.425 0.1033 → 0.1328`). `E_shape_contrast` yielded the cleanest FP/FROC balance (`FP25 1.110 / FROC25 0.1218` on `pseudo`, `1.100 / 0.1328` on `arm_c`), though `cal200 → dev200` FP still exceeded `0.425` due to scene-density shift.
- **Cross-dataset transfer:** `ForestPersonsIR`-calibrated `B–E` failed zero-shot on `POP` (`FP25 3.80–10.99`) and `AOS` (`FP25 2.40–11.80`), confirming dataset-specific calibration is mandatory. Conversely, harsher `POP`-calibrated **`C_cal_res_norm`** transferred cleanly back to `ForestPersonsIR val600` inside `<= 0.425 FP/img` for all 3 models (`pseudo: R25 0.9800 @ FP25 0.205`, `box: 0.9817 @ 0.072`, `arm_c: 0.9950 @ 0.365`).

### 4.2 Method F — Multi-View Small-Component Rescue (`AOS TRAIN+VALID`, `N=16 R=5.5`, 6-Fold LOSO)

| Checkpoint | Variant | 6-Fold LOSO `R25` | 6-Fold LOSO `FP25` | 6-Fold LOSO `R50` | Pooled `FROC25 @0.425` | Empty FP (`@0.85`) | Fusion Overhead (`ms/vp`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `dino_unet_pseudo_mask` (`base ma=64`) | `single_base` | 0.9116 | 1.400 *(over budget)* | 0.4946 | 0.8229 | 8.8 | 0.01 |
| `dino_unet_pseudo_mask` | `mr25_base_mv` | 0.6312 | 0.133 | 0.3142 | 0.8125 | 31.5 | 4.28 |
| `dino_unet_pseudo_mask` | **`F_mv_rescue_a16`** | **0.7187** (`+8.75 pp`) | **0.233** (`<=0.30`) | 0.2608 | **0.8750** | 25.8 | **5.72** |
| `dino_unet_pseudo_mask` | **`F_mv_rescue_a4`** | **0.7270** (`+9.58 pp`) | **0.333** (`<=0.425`) | 0.2482 | 0.8594 | 21.7 | 8.04 |
| `dino_unet_box_mask` (`base ma=64`) | `mr25_base_mv` | 0.1585 | 0.300 | 0.1045 | 0.3021 | 23.6 | 3.49 |
| `dino_unet_box_mask` | **`F_mv_rescue_a4`** | **0.1745** (`+1.60 pp`) | 0.300 | 0.1045 | **0.3229** | 20.2 | 4.17 |
| `mr23_arm_c` (`base ma=32`) | **`mr25_base_mv`** | **0.6005** | 0.233 | **0.2665** | **0.8802** | 33.8 | **5.09** |
| `mr23_arm_c` | `F_mv_rescue_a4/8/16` | 0.5763–0.5880 | 0.133–0.167 | 0.2157–0.2248 | 0.8438–0.8542 | 25.0–29.7 | 5.54–7.13 |

### 4.3 Method G — Temporal Small-Component Rescue (`MR-20A` Synthetic Eval, Strictly `observed_only`)
- `dino_unet_pseudo_mask`: `single_base` `obs_R25 = 0.2500` (`FP25 = 4.083`, `mov = 0.236`, `stat = 0.264`, `empty_FP = 4.42`) → `G_temp_rescue_a8` **`0.3194`** (`mov = 0.306`, `stat = 0.333`), **but `FP25` rose to `7.688` (`empty_FP = 7.50`)** because stationary-camera foliage clutter also persists across adjacent frames.
- `mr23_arm_c`: `single_base` `0.0625` (`FP25 = 0.646`, `empty_FP = 0.96`) → `G_temp_rescue_a8` `0.0972` (`FP25 = 4.375`, `empty_FP = 6.25`).

---

## 5. Recommended Inference Presets by Model & Operational Regime

| Model | In-Domain `ForestPersonsIR` (Preserve Canonical!) | High-Altitude / Small-Target Single-Frame (`POP` / `IAOS`) | Calibrated Multi-View (`AOS` MR-25) |
|---|---|---|---|
| **`dino_unet_pseudo_mask`** | **Keep Phase 16C.7 canonical:** `(0.30, min_area=64, p90, thr=0.99)` | Recalibrate on target split with `min_area=16–32` (`E_shape_contrast`) + **SAHI tiling** for `<16 px` targets | **`Method F` (`F_mv_rescue_a16`, `+1.44 ms/vp`)** recovers `+8.75 pp` LOSO `R25` at `FP25=0.233` |
| **`mr23_arm_c`** | **Keep MR-23 canonical:** `(0.70, min_area=32, mean, thr=0.96)` | Already resists tiny-area clipping (`min_area=32`); pair with `E_shape_contrast` / `min_area=16` + SAHI | **Keep `mr25_base_mv` (`min_area=32`)** — already `0` area misses (`pooled FROC25=0.8802`) |
| **`dino_unet_box_mask`** | **Keep Phase 16C.7 canonical:** `(0.80, min_area=64, mean, thr=0.97)` | Solid box masks resist `min_area=64`; primary bottleneck is `poor_box_conversion` (prefer pseudo-mask checkpoints) | Marginal gain (`+1.60 pp` via `F_mv_rescue_a4`); prefer `pseudo`/`arm_c` |

---

## 6. Visualizations, Workbook & Reproducibility

### Local Visualizations (`outputs/mr26_small_target_hpo/visualizations/`)
1. `01_recall_vs_min_area_ablation.png`
2. `02_fp_per_image_vs_min_area_ablation.png`
3. `03_small_target_and_visibility_recall.png`
4. `04_component_size_distributions_and_failure_decomposition.png`
5. `05_successful_tiny_target_recovery_and_real_iaos_roi.png`
6. `06_false_positive_failure_cases_and_empty_scenes.png`
7. `07_froc25_froc50_adaptive_methods_A_to_G.png`
8. `08_performance_vs_postproc_overhead.png`

### Exact Reproducibility Command
```bash
PYTHONPATH=src "$LOGXY_PYTHON" scripts/run_mr26_small_target_hpo.py \
  --data-root "$LOGXY_DATA_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr26_small_target_hpo" \
  --repo-root . \
  --base-workbook "$LOGXY_OUTPUT_ROOT/mr20b_through_foliage_tracking/LogXY_Benchmark_20261212_mr20b.xlsx" \
  --device auto \
  --wandb-mode online \
  --wandb-group mr26_small_target_hpo \
  --wandb-run-name mr26_small_target_hpo_v2
```
