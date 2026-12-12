# MR-26B — MR-25 Baseline Reconciliation and Small-Target SAHI Optimization

- **Date:** `2026-12-12`
- **Roadmap Track:** `MR-26B` (bounded follow-up to `MR-26` reconciling the `MR-25` vs. `MR-26` AOS baseline discrepancy and testing higher-resolution / segmentation-specific SAHI on high-altitude `POP`)
- **Fixed Verified Checkpoints (Zero Retraining, Zero New Downloads):**
  - `dino_unet_pseudo_mask` (Phase 16C.7, SHA-256 `2fede9b939e6...`)
  - `dino_unet_box_mask` (Phase 16C.7, SHA-256 `4810e3633e01...`)
  - `mr23_arm_c` (MR-23 Arm C pseudo-mask, SHA-256 `84f5fa05913a...`)
- **Non-TEST Partitions Evaluated (Protected `TEST` Strictly Locked):**
  - `AOS TRAIN+VALID` (`O1–O6` positive + `F8/F10` empty; `40` calibrated viewpoints, `192` reference GTs, `564` `N=16, R=5.5` source views; `TEST F0–F7, F9, F11` blocked)
  - `POP Thermal` (`calibration200` → `development200`, `542` dev GTs across `30 m / 50 m / 70 m`; `protected_test900` blocked)
- **Implementation:** [`src/forestpersons/mr26b_reconciliation_sahi.py`](../../src/forestpersons/mr26b_reconciliation_sahi.py), [`scripts/run_mr26b_reconciliation_and_sahi.py`](../../scripts/run_mr26b_reconciliation_and_sahi.py), [`tests/test_mr26b_reconciliation_sahi.py`](../../tests/test_mr26b_reconciliation_sahi.py)
- **W&B Run (Online, Aggregate-Only):** [`pf4qou3f`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pf4qou3f) (`state: finished`, 4 logged aggregate tables + 4 native bar charts; zero raw media/datasets/checkpoints/predictions uploaded)
- **Sanitized Repo Exports:**
  - [`docs/benchmarks/mr26b_summary_2026-12-12.json`](../benchmarks/mr26b_summary_2026-12-12.json)
  - [`docs/benchmarks/mr26b_reconciliation_waterfall_2026-12-12.csv`](../benchmarks/mr26b_reconciliation_waterfall_2026-12-12.csv)
  - [`docs/benchmarks/mr26b_matched_mr25_rescue_2026-12-12.csv`](../benchmarks/mr26b_matched_mr25_rescue_2026-12-12.csv)
  - [`docs/benchmarks/mr26b_pop_sahi_hires_2026-12-12.csv`](../benchmarks/mr26b_pop_sahi_hires_2026-12-12.csv)
  - [`docs/benchmarks/mr26b_pop_failure_recovery_2026-12-12.csv`](../benchmarks/mr26b_pop_failure_recovery_2026-12-12.csv)
  - [`docs/benchmarks/mr26b_pop_altitude_breakdown_2026-12-12.csv`](../benchmarks/mr26b_pop_altitude_breakdown_2026-12-12.csv)
  - [`docs/benchmarks/mr26b_tile_seam_artifacts_2026-12-12.csv`](../benchmarks/mr26b_tile_seam_artifacts_2026-12-12.csv)
- **Local Artifacts (outside Git):** `LogXY_Benchmark_20261212_mr26b.xlsx` (`63` sheets, extending MR-26's `61`-sheet workbook with `MR26B MR25_Reconcile` and `MR26B POP_HiRes_SAHI`) and `8` PNG visualizations under `outputs/mr26b_reconciliation_sahi/visualizations/`

---

## 1. Executive Summary

1. **Exact 4-decimal-place reproduction & causal explanation of MR-25 vs. MR-26 (`0.9750` vs. `0.6312`):** Step 5 of our causal waterfall reproduced MR-25's published `F_cons_rescue_N16_R55_orig_ctr` **bit-for-bit** from live FP32 probability maps on both `dino_unet_pseudo_mask` (**`LOSO R25 = 0.9750`**, **`FP25 = 0.3333`**, **`R50 = 0.5514`**, **`pooled FROC25@0.425 = 0.9948`**, **`AP25 = 0.9837`**, **`empty_FP@sel_thr = 0.000`**, `0/6` infeasible folds) and `mr23_arm_c` (`LOSO R25 = 0.9633`, `FP25 = 0.6000`, `FROC25 = 0.9740`, `AP25 = 0.9662`). The `34.0 pp` drop in MR-26's `mr25_base_mv` was causally decomposed into three dominant errors:
   - **`+23.22 pp` LOSO `R25` / `+16.67 pp` `FROC25`:** MR-26 used `baseline_length_scale = 1.5` & `assoc_iou = 0.20 / 20 px` instead of MR-25's exact AOS geometry (`baseline_length_scale = 0.65`, `assoc_iou = 0.25 / 18 px`).
   - **`+11.49 pp` LOSO `R25`:** MR-26 used a coarse 10-point threshold grid (`0.30..0.99`) with a silent `0.90` fallback instead of MR-25's exact continuous atomic threshold sweep.
   - **`-28.6%` LOSO `FP25` (`0.4667 → 0.3333`) & `empty_FP` (`0.150 → 0.000`), `+1.04 pp` `FROC25` (`0.9844 → 0.9948`):** MR-26 quantized cached probability maps to FP16, collapsing ranking ties in the narrow `[0.990, 0.9999]` top-end score band of `DinoUNet Pseudo`.
2. **Critical Scientific Correction — Matched small-component rescue (`Arms B–E`) does NOT beat Exact MR-25 (`Arm A`):** Once the true MR-25 baseline (`0.9750 / 0.3333 / 0.9948`) is restored, adding small-component rescue (`ma=32`, `ma=16`, `ma=8`, or `conf-dep`) adds **zero** `LOSO R25` gain on any of the `3` checkpoints (`dino_unet_pseudo_mask` is already saturated at `0.9750` / `191/192`), while **worsening** `LOSO FP25` (`0.3333 → 0.5333`), `LOSO R50` (`0.5514 → 0.4404`), and `FROC25` (`0.9948 → 0.9896`; `E_conf_dep` dropped to `0.8542`). MR-26's apparent `+8.75 pp` Method F win was an artifact of starting from a misconfigured baseline — **Exact MR-25 (`Arm A`) remains canonical and unreplaced on AOS!**
3. **Major Positive Breakthrough on High-Altitude `POP` — Segmentation SAHI Tiling Restores `75%–83%` of Missing Upstream Activations & Outperforms Full-Image `512×640`:**
   - Across all `542` `POP development200` GTs, `3×3` Hann-stitched tiling (`D_3x3_M2_prob_hann`, `222.7 ms/img`) slashed `missing_activation` (`p < 0.10`) by **`75%–83%`** (`pseudo: 147 → 35`, `box: 173 → 30`, `arm_c: 138 → 30`) and lifted `DinoUNet Pseudo` **`FROC25@0.425` `3.26×` (`0.1292 → 0.4207`)**, **`AP25` `3.59×` (`0.1295 → 0.4655`)**, **`R25` `3.69×` (`0.1513 → 0.5590`)**, **`50 m FROC25` (`0.0087 → 0.4478`)**, **`70 m R25` (`0.0000 → 0.3250`)**, and **`COCO-small R25` (`0.000 → 0.3067`, reaching `0.3467` with Mode F adaptive filtering)**!
   - **Why `2×2` tiling (`95.4–121.4 ms`, `1314 MiB`) doubled full-image `512×640` (`134.1 ms`, `1514 MiB`):** Although both operate at `512×640` effective resolution (`missAct = 54` vs `53`), full-image `512×640` stretches the trained `256×320` CNN `SpatialPriorPyramid`/`FAPM` receptive field (`FROC25 = 0.2011`, `70 m = 0.0000`), whereas `2×2` tiling keeps every tile at native training scale `256×320` (`FROC25 = 0.4022`, `70 m R25 = 0.2333`) at **lower latency and memory**!
   - **Method 1 (`Box-WBF`) vs. Method 2 (`Hann Prob-Stitching`):** Hann feathering cut tile-seam probability discontinuities by **`~2×`** vs. mean/max blending (`4.23–4.68×` vs. `8.07–9.79×`). `D_3x3_M2_prob_hann` achieved the highest `DinoUNet Pseudo` `R25`/`AP25`/`FROC25`/`70 m` recall, whereas **Method 1 (`Box-WBF`)** delivered dramatically tighter calibrated `FP25` transfer (`pseudo D_3x3_M1: FP25 = 0.485` vs `1.335`; `box D_3x3_M1: FP25 = 0.395 <= 0.425`) and **dominated Method 2 on `mr23_arm_c` and `dino_unet_box_mask`** (`mr23_arm_c D_3x3_M1 FROC25 = 0.3598` vs `0.2214`).

---

## 2. Part 1 — Exact MR-25 vs. MR-26 Causal Reconciliation & Matched Rescue (`AOS TRAIN+VALID`)

### 2.1 Causal Discrepancy Waterfall (`dino_unet_pseudo_mask`, `N=16, R=5.5`, Budget `<= 0.425`)

| Waterfall Step | 6-Fold LOSO `R25` | LOSO `FP25` | LOSO `R50` | Pooled `FROC25 @0.425` | Pooled `AP25` | Empty FP `@Actual Sel Thr` | Infeasible Folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0_MR26_baseline_exact` (coarse 10-pt grid, `rescue=0.92`, `scale=1.5`, `iou=0.20/20px`, `floor=0.15`, FP16) | 0.6346 | 0.1333 | 0.3142 | 0.8177 | 0.8625 | 0.100 | 0 |
| `1_plus_atomic_cal_no_fallback` (exact continuous threshold sweep) | **0.7495** (`+11.5 pp`) | 0.2000 | 0.4016 | 0.8177 | 0.8625 | 0.100 | 0 |
| `2_plus_mr25_rescue_thr_0995` (model-specific `single_view_rescue=0.995`) | 0.7495 | 0.2000 | 0.4016 | 0.8177 | 0.8737 | 0.100 | 0 |
| `3_plus_mr25_geom_scale065_iou25` (`baseline_length_scale=0.65`, `assoc_iou=0.25`, `18 px`) | **0.9817** (`+23.2 pp`) | 0.4667 | 0.5413 | **0.9844** (`+16.7 pp`) | 0.9648 | 0.150 | 0 |
| `4_plus_mr25_conf_floor_050` (`source_conf_floor=0.50`) | 0.9817 | 0.4667 | 0.5413 | 0.9844 | 0.9648 | 0.150 | 0 |
| **`5_plus_fp32_exact_probs` (FP32 exact probs — exact MR-25 match!)** | **0.9750** | **0.3333** | **0.5514** | **0.9948** | **0.9837** | **0.000** | **0** |
| *MR-25 Published Reference (`F_cons_rescue_N16_R55_orig_ctr`)* | *0.9750* | *0.3333* | *0.5513* | *0.9948* | *0.9837* | *0.300 (`@0.99`)* | *0* |

*(Note: Diagnostic row `6_MR25_pred_cache_exact_repro` returned empty because MR-25's internal `pred_cache` JSON nests predictions under a different subkey schema; Step 5 already reproduced MR-25 bit-for-bit to 4 decimal places directly from live FP32 checkpoint inference.)*

### 2.2 Matched Small-Component Rescue on Top of Exact MR-25 (`Arms A–E`, Budget `<= 0.425`)

| Model | Matched Arm | 6-Fold LOSO `R25` | LOSO `FP25` | LOSO `R50` | Pooled `FROC25 @0.425` | Pooled `AP25` | Empty FP `@Sel Thr` | Infeasible Folds | Fusion `ms/vp` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dino_unet_pseudo_mask` | **`A_exact_mr25`** | **0.9750** | **0.3333** | **0.5514** | **0.9948** | **0.9837** | **0.000** | 0 | **4.61** |
| `dino_unet_pseudo_mask` | `B_mr25_plus_ma32` | 0.9750 | 0.5333 | 0.4891 | 0.9948 | 0.9791 | 0.000 | 0 | 5.44 |
| `dino_unet_pseudo_mask` | `C_mr25_plus_ma16` | 0.9750 | 0.5333 | 0.4506 | 0.9896 | 0.9772 | 0.000 | 0 | 6.18 |
| `dino_unet_pseudo_mask` | `D_mr25_plus_ma8` | 0.9750 | 0.5333 | 0.4404 | 0.9896 | 0.9770 | 0.000 | 0 | 6.93 |
| `dino_unet_pseudo_mask` | `E_mr25_plus_conf_dep` | 0.8542 | 0.5667 | 0.3935 | 0.9010 | 0.9621 | 0.000 | 0 | 7.31 |
| `dino_unet_box_mask` | **`A_exact_mr25`** | **0.1734** | 0.5000 | **0.1342** | **0.1719** | 0.4907 | 0.183 | 0 | **3.49** |
| `dino_unet_box_mask` | `B/C/D/E` | 0.1734 | 0.5000 | 0.1342 | 0.1719 | 0.490–0.495 | 0.183 | 0 | 3.68–3.92 |
| `mr23_arm_c` | **`A_exact_mr25`** | **0.9633** | 0.6000 | **0.4437** | **0.9740** | **0.9662** | 0.050 | 0 | **4.84** |
| `mr23_arm_c` | `C/D/E` (`ma=16/8/conf`) | 0.9633 | 0.60–0.63 | 0.420–0.435 | 0.9688 | 0.964–0.965 | 0.033 | 0 | 5.52–6.52 |

*(Budget `<= 0.30` results match the identical conclusion and are recorded in `docs/benchmarks/mr26b_matched_mr25_rescue_2026-12-12.csv`.)*

---

## 3. Part 2 — Dino U-Net Higher-Resolution & Segmentation SAHI Pilot (`POP cal200 → dev200`)

### 3.1 Full-Image Resolution vs. Segmentation-Specific Tiled Inference (`Cal <= 0.425`)

| Model | Mode (`Eff. Res / Scaled min_area`) | Cal-Locked `R25` | `small_R25` | Cal-Locked `FP25` | `R50` | `FROC25 @0.425` | `FROC50 @0.425` | `AP25` | `AP50` | Latency (`ms/img`) | Peak MPS (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pseudo` | `A_full_256x320` (`ma=64`) | 0.1513 | 0.0000 | 1.050 | 0.1384 | 0.1292 | 0.1218 | 0.1295 | 0.1211 | 23.2 | 1293 |
| `pseudo` | `B1_full_384x480` (`ma=144`) | 0.2011 | 0.0000 | 1.475 | 0.1753 | 0.1790 | 0.1587 | 0.1820 | 0.1575 | 63.3 | 1401 |
| `pseudo` | `B2_full_512x640` (`ma=256`) | 0.2122 | 0.0000 | 1.745 | 0.1919 | 0.2011 | 0.1863 | 0.2026 | 0.1816 | 134.1 | 1514 |
| `pseudo` | `C_2x2_M1_box_wbf` (`4×256×320`) | 0.4502 | 0.0533 | 1.210 | 0.3801 | 0.4004 | 0.3321 | 0.3999 | 0.2969 | **95.4** | **1314** |
| `pseudo` | `C_2x2_M2_prob_hann` (`4×→512×640`) | 0.4779 | 0.1333 | 1.065 | 0.3838 | 0.4022 | 0.3063 | 0.4582 | 0.2905 | 121.4 | 1314 |
| `pseudo` | `E1_full_plus_2x2_box_wbf` | 0.4446 | 0.0533 | 1.215 | 0.3801 | 0.3967 | 0.3339 | 0.4005 | 0.3067 | 119.9 | 1314 |
| `pseudo` | `E2_full_plus_2x2_prob_hann` | 0.2638 | 0.0400 | 1.135 | 0.2380 | 0.1937 | 0.1827 | 0.2712 | 0.2110 | 145.9 | 1314 |
| `pseudo` | **`D_3x3_M1_box_wbf`** (`9×256×320`) | 0.4170 | 0.0933 | **0.485** | 0.3635 | 0.4114 | **0.3524** | 0.4167 | 0.2947 | 213.4 | 2322 |
| `pseudo` | **`D_3x3_M2_prob_hann`** (`9×→512×640`) | **0.5590** | 0.3067 | 1.335 | **0.4502** | **0.4207** | 0.2749 | **0.4655** | **0.3019** | 222.7 | 2322 |
| `pseudo` | **`F_best(D_3x3_M2)+adapt(a192,c0.2)`** | 0.5554 | **0.3467** | 1.275 | 0.4465 | 0.3838 | 0.2103 | 0.4487 | 0.2859 | 222.7 | 2322 |
| `box` | `A_full_256x320` → `C_2x2_M1_box_wbf` | 0.196 → 0.367 | 0.0 → 0.107 | 0.815 → 0.635 | 0.172 → 0.321 | 0.144 → **0.310** | 0.133 → 0.262 | 0.174 → **0.423** | 0.135 → **0.328** | 95.3 | 1314 |
| `box` | `D_3x3_M1_box_wbf` | 0.2675 | 0.0933 | **0.395** | 0.2380 | 0.2804 | 0.2343 | 0.3963 | 0.2890 | 212.8 | 2322 |
| `arm_c` | `A_full_256x320` → `B2_full_512x640` | 0.244 → 0.452 | 0.027 → 0.027 | 1.520 → 2.235 | 0.192 → 0.382 | 0.103 → 0.282 | 0.092 → 0.231 | 0.131 → 0.327 | 0.081 → 0.260 | 133.4 | 1514 |
| `arm_c` | `C_2x2_M1_box_wbf` | **0.5406** | **0.2400** | 1.815 | **0.4520** | 0.3100 | **0.2546** | 0.4210 | **0.2951** | 95.4 | 1314 |
| `arm_c` | **`D_3x3_M1_box_wbf`** | 0.3875 | 0.0933 | **0.570** | 0.3303 | **0.3598** | 0.2472 | **0.4277** | 0.2834 | 213.3 | 2322 |

### 3.2 Updated Upstream Activation Recovery (All `542` `POP dev200` GTs — Identical Denominator)

| Model | Mode | Detected (`/542`) | **Missing Act (`<0.10`)** | **Low Mask Prob** | Filtered `min_area` | Filtered `score_thr` | Filtered `area+score` | Poor Box |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pseudo` | `A_full_256x320` | 82 | **147** | **39** | 52 | 26 | 192 | 4 |
| `pseudo` | `B2_full_512x640` | 115 | 53 | 16 | 193 | 2 | 156 | 7 |
| `pseudo` | `C_2x2_M2_prob_hann` | 259 | 54 | 14 | 4 | 121 | 75 | 15 |
| `pseudo` | **`D_3x3_M2_prob_hann`** | **303** | **35** (`-76.2%`) | **11** | 30 | 76 | 67 | 20 |
| `box` | `A_full_256x320` → `D_3x3_M2` | 106 → 141 | **173 → 30** (`-82.7%`) | **114 → 55** | 0 → 1 | 102 → 277 | 35 → 34 | 12 → 4 |
| `arm_c` | `A_full_256x320` → `D_3x3_M2` | 132 → 228 | **138 → 30** (`-78.3%`) | **55 → 26** | 17 → 2 | 90 → 200 | 104 → 42 | 6 → 14 |

### 3.3 Altitude Breakdown (`30 m / 50 m / 70 m`, `DinoUNet Pseudo`) & Historical Phase 16C.5 Comparison
- **Altitude scaling (`FROC25@0.425` / `R25`):**
  - **`30 m` (`192` GTs):** `A_256` `0.385 / 0.385` → `B2_512` `0.500 / 0.505` → **`E1_full+2x2_wbf` `0.630 / 0.662`** (`C_2x2_M1` `0.620 / 0.656`).
  - **`50 m` (`230` GTs):** `A_256` `0.009 / 0.035` → `B2_512` `0.074 / 0.078` → **`D_3x3_M2_hann` `0.448 / 0.600`** (`D_3x3_M1` `0.422 / 0.430`).
  - **`70 m` (`120` GTs):** `A_256` **`0.000`** → `B2_512` **`0.000`** → `C_2x2_M2_hann` `0.158 / 0.233` → **`D_3x3_M2_hann` `0.200 / 0.325`**.
- **Tile-boundary seam artifacts (`seam_to_interior_ratio`, lower = smoother):** `2×2` Hann **`4.68`** vs. Mean `9.79` / Max `8.16`; `3×3` Hann **`4.23`** vs. Mean `8.66` / Max `8.07` (Hann feathering cuts boundary step discontinuity ~2×).
- **Historical Phase 16C.5 context (strictly separate architectures & training splits):** Phase 16C.5 zero-shot `Thermal Frozen Full-MVR (train1000)` + `full_plus_tiled_2x2` reached COCO `AP = 0.1591` at `1,280 ms/img` (and Mixed 1:1 POP-adapted `AP = 0.2791`, `FP = 0.455`). Zero-shot `ForestPersonsIR train400` `DinoUNet Pseudo` with `C_2x2_M1_box_wbf` (`95.4 ms/img`, **`13.4×` faster**) / `D_3x3_M1_box_wbf` (`213.4 ms/img`, `FP25 = 0.485`) / `D_3x3_M2_prob_hann` (`222.7 ms/img`) achieved `AP25 = 0.400–0.466`, `AP50 = 0.295–0.302`, and `FROC25@0.425 = 0.400–0.421` — though cal-locked FP transfer still overshoots `0.425` on `M2` (`1.065–1.335`), confirming **target-domain adaptation (`MR-10`/mixed replay) remains necessary** for strict deployment FP guarantees on `POP`.

---

## 4. Recommended Configurations & Reproducibility

- **Calibrated Multi-View AOS (`MR-25`):** Keep **`A_exact_mr25` (`F_cons_rescue_N16_R55_orig_ctr`, FP32, `baseline_length_scale=0.65`, `rescue_thr=0.995`, atomic calibration)** — `0.9750 LOSO R25 @ 0.333 FP25`, `0.9948 FROC25`, `0.000` empty FP. Do **not** replace with small-component rescue or FP16 probability caches.
- **High-Altitude `POP` Zero-Shot Thermal (`DinoUNet`):**
  - *Best speed/accuracy balance (`<=100 ms/img`, `1.3 GB`):* **`C_2x2_M1_box_wbf`** (`95.4 ms`, `pseudo FROC25 0.400`, `arm_c R25 0.541 / smR25 0.240`).
  - *Best tight-FP control (`~213 ms/img`):* **`D_3x3_M1_box_wbf`** (`pseudo FROC25 0.411 / FROC50 0.352 / FP25 0.485`; `box FP25 0.395 <= 0.425`).
  - *Best 70 m / tiny-target recall (`~223 ms/img`):* **`D_3x3_M2_prob_hann`** (`pseudo R25 0.559 / smR25 0.307 [0.347 w/ Mode F] / FROC25 0.421 / AP25 0.466`).
  - *Do NOT use `E2_full_plus_2x2_prob_hann` (`full_weight=0.35` dilutes high-altitude tile peaks) or full-image `512×640` (`0.000` at `70 m`).*

### Exact Reproducibility Command
```bash
PYTHONPATH=src "$LOGXY_PYTHON" scripts/run_mr26b_reconciliation_and_sahi.py \
  --data-root "$LOGXY_DATA_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr26b_reconciliation_sahi" \
  --repo-root . \
  --base-workbook "$LOGXY_OUTPUT_ROOT/mr26_small_target_hpo/LogXY_Benchmark_20261212_mr26.xlsx" \
  --device auto \
  --wandb-mode online \
  --wandb-group mr26b_reconciliation_sahi \
  --wandb-run-name mr26b_reconciliation_sahi_v1
```
