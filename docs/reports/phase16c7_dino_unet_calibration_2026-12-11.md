# Phase 16C.7 (`MR-02`) — Calibration-Only Inference HPO for `DinoUNetInspired` on ForestPersonsIR

**Date:** 2026-12-11  
**Status:** Completed calibration-only inference HPO (`ForestPersonsIR calibration100 → val600`; **zero retraining**; protected `test1376` untouched)  
**Checkpoints Reused Unchanged (SHA-256 Verified):**
- `thermal_dino_unet_pseudo_mask`: `2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161`
- `thermal_dino_unet_box_mask`: `4810e3633e019fa84ba8d9c1e01309258080520439a8d1ef6374d1d3ccc92b15`

---

## 1. Research Question, Prespecified Protocol, and Exposure Caveat

Phase 16C.6 proved causally that replacing rectangular `box_mask` supervision with box-constrained Otsu `thermal_pseudo_mask` supervision raised `DinoUNetInspired` thermal localization on `ForestPersonsIR val600` from `AP 0.4610 / AP75 0.3449` to `AP 0.6809 / AP75 0.8119` (`24.0 ms/image`). However, its Phase 16C.6 calibration operating point (`mask_threshold=0.30, min_area=8, score_aggregation=mean, score_threshold=0.60`) transferred to **`2.7700` FP/image** on `val600` due to small fragmented connected components.

**Phase 16C.7 question:** Without retraining either checkpoint, can a prespecified deterministic calibration-only grid search over `(mask_threshold, min_area, score_aggregation, score_threshold)` strictly on `calibration100` (`seq 056`) reduce transferred `val600` false positives under the `0.425` (and conservative `0.30`) FP/image budgets while preserving `DinoUNetInspired`'s high-IoU localization?

### Frozen Protocol (Locked Before Inspecting `val600`)
- **Cached FP32 probability maps (`256×320`, batch size 4, MPS):** Extracted once per unchanged checkpoint for `calibration100` (100 imgs, `31.3 MiB`) and `val600` (600 imgs, `187.7 MiB`).
- **Search space (`108` post-processing configs × `22` score thresholds = `2,376` operating points per checkpoint):**
  - `mask_threshold ∈ {0.30, 0.40, 0.50, 0.60, 0.70, 0.80}`
  - `min_area ∈ {8, 16, 24, 32, 48, 64}` (pixels at `256×320`)
  - `score_aggregation ∈ {"mean", "p90", "max"}`
  - `score_threshold ∈ {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99}`
  - Calibration FP/image budgets: `<= 0.425` (standard) and `<= 0.30` (conservative margin).
- **Deterministic selection rule (strictly on `calibration100`):** Filter to `cal_fp_per_image <= budget`, then maximize `(cal_iou50_recall, -cal_fp_per_image, cal_iou75_recall, min_area, mask_threshold, score_threshold)`.
- **Strict metric separation:** Ranked COCO `AP / AP50 / AP75 / AR@100` (verified with `pycocotools`) are computed from **full unthresholded (all retained components, low-threshold)** predictions; locked operating-point metrics (`Recall`, `IoU75 Recall`, `R20/R40`, `Precision`, `F1`, `FP/image`) apply the calibration-locked `score_threshold`; descriptive FROC is reported separately.
- **Historical exposure caveat:** Both `calibration100` (`056_FPV_Person_summer_forest`) and `val600` (`052/073/077`) were previously observed in Phase 16C.6. Results below are a **development calibration diagnostic**, not a deployment claim; protected `test1376` remains untouched and multi-sequence calibration on full `ForestPersonsIR` is required before any locked `test1376` release claim.

---

## 2. Exact Phase 16C.6 Baseline Reproduction Verification

Re-running the unchanged checkpoints via the cached FP32 probability maps reproduced Phase 16C.6 exactly (`reproduced_within_1e4 = true` for both arms):

| Arm | Original Config (`mask_thr / min_area / agg / score_thr`) | `|ΔAP|` | `|ΔAP75|` | `|ΔRecall|` | `|ΔFP/img|` |
|---|---|---:|---:|---:|---:|
| `dino_unet_pseudo_mask` | `0.30 / 8 / mean / 0.60` | `1.3e-5` | `1.9e-6` | `0.0` | `0.0` |
| `dino_unet_box_mask` | `0.70 / 8 / mean / 0.05` | `0.0` | `0.0` | `0.0` | `0.0` |

---

## 3. Calibration-Selected Configurations (`calibration100`, `seq 056`)

Because the top calibration configuration for both arms already achieved `cal_FP/img <= 0.23`, both the `<= 0.425` and conservative `<= 0.30` calibration budgets converged to the **same** calibration-optimal tuple within each arm:

| Arm | Cal Budgets | Selected Config (`mask_thr / min_area / agg / score_thr`) | `cal100` IoU50 Recall | `cal100` IoU75 Recall | `cal100` Precision | `cal100` FP/img |
|---|---|---|---|---:|---:|---:|
| `dino_unet_pseudo_mask` | `<= 0.425` & `<= 0.30` | `0.30 / 64 / p90 / 0.99` | `0.9372` (`179/191`) | `0.7958` | `0.9421` | `0.1100` (`11` FPs) |
| `dino_unet_box_mask` | `<= 0.425` & `<= 0.30` | `0.80 / 64 / mean / 0.97` | `0.7330` (`140/191`) | `0.5759` | `0.8589` | `0.2300` (`23` FPs) |

---

## 4. Locked `ForestPersonsIR val600` Results (`pycocotools`-Verified)

### 4.1 Ranked Quality (Unthresholded Predictions) vs. Locked Operating Point

| Config ID | Config (`mthr/area/agg/sthr`) | Ranked `AP` | Ranked `AP50` | Ranked `AP75` | Ranked `AR@100` | Locked `Recall` | Locked `IoU75 Rec` | `R20 / R40` | `Precision` | `F1` | Locked `FP/img` | FROC `IoU50 / IoU75 @0.425` | Total Latency (`fwd+post`) | Peak MPS |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| `pseudo_orig_p16c6` | `0.30 / 8 / mean / 0.60` | **0.6809** | 0.9203 | **0.8120** | **0.7585** | 0.9550 | **0.8733** | `0.9718 / 0.9703` | 0.2564 | 0.4042 | 2.7700 | `0.9517 / 0.8667` | `24.13 ms` (`23.64+0.50`) | `1208 MiB` |
| **`pseudo_cal_0425` / `030`** | **`0.30 / 64 / p90 / 0.99`** | 0.6673 | 0.9237 | 0.7938 | **0.7585** | 0.9550 | **0.8733** | `0.9718 / 0.9703` | 0.7569 | 0.8445 | **0.3067** | `0.9550 / 0.8733` | `24.10 ms` (`23.64+0.46`) | `1208 MiB` |
| `box_orig_p16c6` | `0.70 / 8 / mean / 0.05` | 0.4610 | 0.9633 | 0.3449 | 0.5365 | 0.9783 | 0.5167 | `0.9718 / 0.9934` | 0.4879 | 0.6511 | 1.0267 | `0.9783 / 0.4917` | `23.90 ms` (`23.54+0.36`) | `1208 MiB` |
| **`box_cal_0425` / `030`** | **`0.80 / 64 / mean / 0.97`** | 0.4866 | **0.9740** | 0.3971 | 0.5643 | **0.9817** | 0.5717 | `0.9812 / 0.9934` | **0.8147** | **0.8904** | **0.2233** | `0.9817 / 0.5633` | `23.89 ms` (`23.54+0.35`) | `1208 MiB` |

*(Process max RSS: `903–1,063 MiB`. `R70 / R100` remained `0.8571 / 0.8571` for `pseudo_*` and `0.9429 / 0.9388` for `box_*`. `pseudo_cal_0425` and `pseudo_cal_030` are identical because `cal_FP=0.11 <= 0.30`; same for `box_cal_0425`/`030` at `cal_FP=0.23 <= 0.30`.)*

### 4.2 Paired FP Reduction, Lost True Positives, and Localization Changes

| Comparison | `ΔFP/img` (`ΔFP` count) | FP Reduction | `<= 0.425` / `<= 0.30` Transfer | `ΔTP@50` (`Lost / Gained`) | `ΔTP@75` (`Lost / Gained`) | Shared TP Mean / Median IoU (`ΔMean`) | `ΔAP` / `ΔAP75` |
|---|---:|---:|---|---|---|---|---|
| `pseudo_cal_*` vs `pseudo_orig` | **`-2.4633`** (`-1,478`) | **`88.93%`** | **`PASS` (`0.3067`) / `FAIL` (`+0.0067`)** | `0` (`0 / 0`) | `0` (`0 / 0`) | `0.8723 / 0.8955` (`0.0000`) | `-0.0136` / `-0.0182` |
| `box_cal_*` vs `box_orig` | **`-0.8033`** (`-482`) | **`78.25%`** | **`PASS` (`0.2233`) / `PASS`** | `+2` (`0 / +2`) | `+33` (`-3 / +36`) | `0.7493 → 0.7626` (`+0.0133`) | `+0.0256` / `+0.0522` |

### 4.3 Per-Sequence `val600` Transfer Diagnostic (Why Multi-Sequence Calibration Still Matters)

| Config ID | `052_FPV` (`R50 / R75 / FP/img`) | `073_FPV` (`R50 / R75 / FP/img`) | `077_FPV` (`R50 / R75 / FP/img`) | Aggregate `val600` `FP/img` |
|---|---|---|---|---:|
| `pseudo_orig_p16c6` | `0.980 / 0.895 / 5.065` (`1013` FPs) | `0.885 / 0.745 / 2.395` (`479` FPs) | `1.000 / 0.980 / 0.850` (`170` FPs) | `2.7700` |
| **`pseudo_cal_0425`/`030`** | `0.980 / 0.895 /` **`0.695`** (`139` FPs) | `0.885 / 0.745 / 0.220` (`44` FPs) | `1.000 / 0.980 / 0.005` (`1` FP) | **`0.3067`** |
| `box_orig_p16c6` | `1.000 / 0.610 / 1.745` (`349` FPs) | `0.940 / 0.375 / 1.280` (`256` FPs) | `0.995 / 0.565 / 0.055` (`11` FPs) | `1.0267` |
| **`box_cal_0425`/`030`** | `1.000 / 0.675 /` **`0.540`** (`108` FPs) | `0.950 / 0.425 / 0.125` (`25` FPs) | `0.995 / 0.615 / 0.005` (`1` FP) | **`0.2233`** |

---

## 5. Key Scientific Findings and Explicit Caveats

1. **Calibration-only post-processing solves aggregate `val600` FP budget transfer with zero lost true positives:** Raising `min_area` from `8 → 64` px and switching component confidence from `mean → p90` (`score_thr=0.99`) cut `thermal_pseudo_mask` false positives by **`88.93%`** (`2.7700 → 0.3067` FP/image, `-1,478` FPs) while losing **`0` of `573` IoU50 TPs** and **`0` of `524` IoU75 TPs**, lifting Precision `0.2564 → 0.7569`, F1 `0.4042 → 0.8445`, and descriptive `FROC IoU75@0.425` `0.8667 → 0.8733` — all at **`24.1 ms/image` (~41.5 FPS)** with zero retraining.
2. **Causal advantage of thermal pseudo-masks remains decisive after optimizing both arms:** Even after `box_mask` improved substantially via calibration HPO (`FP/img 1.0267 → 0.2233`, `AP75 0.3449 → 0.3971`), `thermal_pseudo_mask` still leads `box_mask` by **`+0.3966` AP75** (`0.7938` vs `0.3971`), **`+30.17` pp locked IoU75 recall** (`0.8733` vs `0.5717`), and **`+0.1098` shared mean IoU** (`0.8723` vs `0.7626`).
3. **Why unthresholded ranked `AP`/`AP75` shifted by `-0.0136 / -0.0182` despite zero lost TPs:** Keeping `mask_threshold=0.30` left all 573 true-positive boxes geometrically identical (`Δ mean IoU = 0.0000`, `AR@100 = 0.7585`), while `p90` score aggregation slightly compressed top-end confidence ordering (`0.99+`) relative to `mean` on high-peak distractors in `seq 052` (and `AP_large 0.430 → 0.394`). Ranked `AP50` improved (`0.9203 → 0.9237`) and descriptive `FROC IoU75@0.425` rose (`0.8667 → 0.8733`).
4. **Honest limitations — NOT yet deployment-ready:**
   - **Conservative `0.30` budget marginally missed (`0.3067` vs `0.3000`, 4 excess FPs).**
   - **Sequence heterogeneity:** Sequence `052_FPV` accounts for **`139 / 184` (`75.5%`)** of remaining `pseudo_cal_*` FPs (`0.695` FP/image individually, still exceeding `0.425`), confirming that single-sequence `calibration100` (`seq 056`) does not guarantee worst-sequence FP control.
   - **Grid-boundary saturation & high-altitude scale risk:** Both `min_area=64` (at `256×320`, corresponding to `~256 px²` or `~16×16 px` at `512×640`) and `score_threshold=0.99` sit at the upper edge of the prespecified grid. We did **not** expand the grid post-hoc to preserve zero `val600` leakage; furthermore, `min_area=64` could suppress tiny `<16×16` targets on high-altitude datasets (`POP`, `AIResQ`, `WiSARD`) and must be re-calibrated per scale regime.
   - **Historical exposure:** Because `val600` was previously observed in Phase 16C.6, this result justifies advancing `DinoUNetInspired` to full-dataset multi-sequence calibration (`MR-10` on cluster GPUs) before any single locked evaluation on protected `test1376`.

---

## 6. Tracking and Artifacts

- **Online W&B run:** [`2nh0877g`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2nh0877g) (`project=logxy`, `group=phase16c7_dino_unet_calibration`, 5 structured comparison/grid/FROC/sequence tables + 5 native aggregate bar charts; zero datasets, images, raw predictions, caches, or checkpoints uploaded; live browser rendering unverified).
- **Version-controlled artifacts:**
  - `src/forestpersons/segmentation/proposals.py` (`score_aggregation ∈ {mean, p90, max}` + fast 8-connected components)
  - `scripts/run_phase16c7_dino_unet_calibration.py`
  - `tests/test_phase16c7_dino_unet_calibration.py`
  - `docs/benchmarks/phase16c7_dino_unet_calibration_2026-12-11.{json,csv}`
- **Local outputs (outside Git):** `$LOGXY_OUTPUT_ROOT/phase16c7_dino_unet_calibration/` (`frozen_protocol.json`, `calibration_grid.csv`, `locked_calibration_selections.json`, `aggregate.json`, `summary.csv`, `per_sequence_transfer.csv`, `prob_cache/*.npz`, `val600_predictions/*.json`, `phase16c7_calibration_comparison.png`, `phase16c7_froc_curves.png`, and cumulative workbook `LogXY_Benchmark_20261211_phase16c7.xlsx` with 39 sheets).
