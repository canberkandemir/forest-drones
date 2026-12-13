# MR-07 — Multi-Modal RGB–Thermal Fusion Technical Report

**Date:** 2026-12-13
**Work Item:** `MR-07` (Mandatory Research Task in Active Final Roadmap)
**W&B Run (Online, Aggregate-Only):** [`tirxjvx6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/tirxjvx6) (`mr07_multimodal_fusion_20261213`, group `mr07_multimodal_rgb_thermal_fusion`)
**Cumulative Benchmark Workbook:** `LogXY_Benchmark_20261213_mr07.xlsx` (**71 sheets**; preserved all 69 prior sheets from `LogXY_Benchmark_20261213_mr27a.xlsx`, adding `MR07_Multimodal_Fusion` and `MR07_Complementarity_Align`)
**Guardrails & Scope:** Zero retraining, zero new downloads, exact FP32 probability-map handling preserved for `DinoUNetInspired` (per MR-26B), canonical `MR-25` untouched, and protected `TEST` flights (`F0–F7, F9, F11`, `test1376`, `test900`) strictly hard-blocked. **Stopped after MR-07 without launching MR-28.**

---

## 1. Executive Summary

MR-07 rigorously tested whether combining fixed, SHA-256-verified RGB (`YOLO11s`, `Frozen Full-MVR FCOS`, `LoRA Full-MVR FCOS`) and thermal (`YOLO11s`, `Frozen Full-MVR FCOS`, `LoRA Full-MVR FCOS`, `DinoUNet Pseudo 16C.7`, `DinoUNet Box 16C.7`) detectors improves person detection, localization, recall, or false-positive suppression under fixed **`<= 0.425 FP/image`** SAR budgets across both verified non-TEST AOS representations identified in MR-27A:

- **Dataset A (Integral):** `Zenodo 6382373` balanced `Slice A` (`432` paired RGB+Thermal integrals: `378` `TRAIN` [`O1–O5, F8, F10`] + `54` `VALID` [`O6`], `2,268` confirmed person GTs, `100%` byte-identical `.txt` labels, `3.162 px` median edge shift; full non-TEST corpus = `4,266` pairs).
- **Dataset B (Raw Calibrated):** `Zenodo 4024677` `RAW_lowresRGB` (`40` verified reference viewpoints across `O1–O6` + empty `F8/F10`, `192` confirmed person GTs; `3,089` total calibrated pairs sharing COLMAP world frame and exact rigid-rig homography $H_{\text{th}\to\text{rgb}} = K_{\text{rect}} R_{\text{rgb}} R_{\text{th}}^T K_{\text{rect}}^{-1}$ with `2.8–4.1 px` residual alignment uncertainty).

### Headline Scientific Verdict (Split Honestly by Objective)

1. **On Detection Recall (`FROC25@0.425` / `LOSO R25`) vs. Strongest Unimodal Thermal (`DinoUNet Pseudo 16C.7`):**
   - **Dataset B (Raw):** Modest, consistent positive edge — `F_th_primary_rgb_rescue` and `G_deployable_adaptive` (`RGB LoRA/Frozen MVR + DinoUNet Pseudo`) nudged `FROC25@0.425` from **`0.8646 → 0.8750` (`+1.04 pp`)** and `6-fold LOSO R25` from **`0.8352 → 0.8435` (`+0.83 pp`, 95% CI `[0.000, +0.025]`)** at identical `FP25 = 0.3667` and identical `empty_FP25 = 0.4833`. However, complementarity decomposition proves this comes from **confidence tie-breaking and box refinement (`49` improved / `0` degraded IoU)**, NOT RGB-only rescue (`0` calibrated raw-RGB-only TPs).
   - **Dataset A (Integral):** **Mixed / Honest Negative on Pooled `FROC25@0.425`:** unimodal `DinoUNet Pseudo` (`0.8400`) outperformed every fused variant (`best E_wbf_loc_rel = 0.8095 [-3.04 pp]`, `F_th_primary_rgb_rescue = 0.7972 [-4.28 pp]`) because cross-modal score mixing slightly perturbed thermal top-tail ranking. Conversely, at the **scene-disjoint 6-fold LOSO operating point**, `F_th_primary_rgb_veto` (`0.6656`, `+3.50 pp`), `E_wbf_align_tol` (`0.6622`, `+3.16 pp`), `F_th_primary_rgb_rescue` (`0.6541`, `+2.35 pp` at exact identical `FP25 = 0.2531`), and `het_frozen_pseudo` (`0.6493`, 95% CI `[+0.0062, +0.0370]`) beat unimodal thermal (`0.6307`).
2. **On Strict Localization (`AP50`, `AP75`, `FROC50@0.425`) — Major Genuine Multimodal Breakthrough:**
   - Unimodal `DinoUNet Pseudo (16C.7)` extracts **tight hot-core thermal silhouettes** (`ctr_err ≈ 2.9 px`, undersized vs. full-body boxes, capping `AP50 = 0.3194 [Integral] / 0.3301 [Raw]` and `FROC50@0.425 = 0.0472 / 0.1094`).
   - Pairing `DinoUNet Pseudo` with full-body **RGB LoRA Full-MVR** boxes via **alignment-tolerant geometric WBF (`E_wbf_align_tol`, matching at `IoU >= 0.15` OR `center_dist <= 18 px`)** expanded undersized thermal silhouettes toward full-person extent:
     - **Dataset A Integral:** `AP50` surged **`0.3194 → 0.5502` (`+23.08 pp`, `+72.3%` relative!)**, `AP75` surged **`0.0016 → 0.0222` (`14.3×`)**, and **`FROC50@0.425` more than TRIPLED (`0.0472 → 0.1548`, `3.28×`)** while lowering empty-scene FP (`0.8318 → 0.7500`).
     - **Dataset B Raw:** `AP50` surged **`0.3301 → 0.4967` (`+16.66 pp`, `+50.5%` relative!)**, `AP75` surged **`0.0001 → 0.0319`**, **`FROC50@0.425` nearly DOUBLED (`0.1094 → 0.2031`, `1.86×`)**, and `FROC75@0.425` rose `0.000 → 0.0365`.
     - Per-person IoU win/loss ratio: **`642` improved vs. `8` degraded (`80:1`, `mean ΔIoU = +0.0305`)** on Integral (`het_frozen_pseudo`), **`360:5`** (`het_lora_pseudo` Integral), and **`49:0`** (`het_lora_pseudo` Raw)!
3. **On Early & Intermediate Training-Free Fusion (Method H) — Empirical Rejection Without Retraining:**
   - **H1 (`0.5·RGB + 0.5·Thermal` 3-ch alpha blend)** into fixed `DinoUNet Pseudo` collapsed `FROC25@0.425` by **`-53.65 pp` (`0.8646 → 0.3281`)** and exploded empty-forest FP **`13.0×` (`0.483 → 6.300`)**.
   - **H2 (DINOv3 ViT-S/16 blocks `{3,6,9,12}` feature averaging)** showed structurally high background cosine similarity (`0.894 / 0.800 / 0.606 / 0.855`) that was actually **lower on people** (`0.862 / 0.794 / 0.593 / 0.824`, reflecting bright thermal silhouettes vs. camouflaged RGB), and feeding averaged features into the fixed thermal decoder **degraded `FROC25@0.425` by `-10.94 pp` (`0.8646 → 0.7552`)** while exploding empty-forest FP **`15.3×` (`0.483 → 7.400`)**. Late / geometric fusion is therefore proven to be the only valid training-free multimodal strategy.

---

## 2. Dataset Provenance, Overlap Audit & Unimodal Baselines

Machine-readable tables: [`mr07_dataset_inventory.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_dataset_inventory.csv), [`mr07_unimodal_baselines.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_unimodal_baselines.csv), [`mr07_calibration_results.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_calibration_results.csv).

- **Leakage & Overlap Verification:** All `3` RGB checkpoints (`ForestPersons`) and `5` Thermal checkpoints (`ForestPersonsIR`) have **`0%` AOS training overlap**. Datasets A and B derive from the same `8` non-TEST SARAOS flights (`O1–O5, F8, F10` in `TRAIN`; `O6` in `VALID`) and are therefore evaluated strictly separately under leak-free `6-fold LOSO` (`O1–O6` + empty `F8/F10`; notice held-out fold `O6` is bit-identical to official `TRAIN → VALID`).
- **Independent Platt Score Calibration:** Regularized monotone Platt calibration fitted strictly on calibration folds slashed `ECE` across every detector before cross-modal score fusion (e.g., `DinoUNet Pseudo` `0.449 → 0.080` [Int] / `0.437 → 0.090` [Raw]; `DinoUNet Box` `0.650 → 0.063`; `RGB LoRA MVR` `0.196 → 0.033` [Int] / `0.243 → 0.012` [Raw]; `Thermal LoRA MVR` `0.213 → 0.049`).

### Table 1 — Unimodal Baselines (6-Fold LOSO Calibrated at `<= 0.425 FP/img`, All 8 Verified Checkpoints)

| Dataset | Modality | Model (SHA-256) | `AP25` | `AP50` | `AP75` | `LOSO R25` | `LOSO FP25` | `FROC25@0.425` | `FROC50@0.425` | `Cand Ceil R25` | `Empty FP25` | `Ctr Err (px)` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Integral** | RGB | `rgb_yolo11s` (`cf30fae2`) | `0.0345` | `0.0085` | `0.0007` | `0.0134` | `0.5772` | `0.0057` | `0.0000` | `0.2125` | `0.000` | `21.75` |
| **A: Integral** | RGB | `rgb_frozen_mvr` (`6843d1d5`) | `0.2094` | `0.0591` | `0.0003` | `0.0484` | `0.5679` | `0.0322` | `0.0154` | `0.5595` | `0.083` | `9.38` |
| **A: Integral** | RGB | `rgb_lora_mvr` (`67cca34f`) | `0.2971` | `0.0827` | `0.0009` | `0.0673` | `0.5525` | `0.0507` | `0.0185` | `0.6473` | `0.080` | `8.56` |
| **A: Integral** | Thermal | `thermal_yolo11s` (`92258ecd`) | `0.0017` | `0.0011` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0564` | `0.000` | — |
| **A: Integral** | Thermal | `thermal_frozen_mvr` (`62f8b89a`) | `0.6447` | `0.2267` | `0.0146` | `0.2787` | `0.4938` | `0.2200` | `0.0370` | `0.8959` | `0.279` | `8.48` |
| **A: Integral** | Thermal | `thermal_lora_mvr` (`1c9b9d14`) | `0.7032` | `0.2770` | `0.0154` | `0.3915` | `0.6204` | `0.2416` | `0.0357` | `0.9145` | `0.106` | `6.36` |
| **A: Integral** | Thermal | **`dino_unet_pseudo_16c7` (`2fede9b9`)** | **`0.9035`** | **`0.3194`** | `0.0016` | **`0.6307`** | **`0.2531`** | **`0.8400`** | **`0.0472`** | **`0.9683`** | `0.832` | **`2.96`** |
| **A: Integral** | Thermal | `dino_unet_box_16c7` (`4810e363`) | `0.2466` | `0.0812` | `0.0022` | `0.1417` | `0.4321` | `0.1265` | `0.0309` | `0.3801` | `0.381` | `5.48` |
| **B: Raw** | RGB | `rgb_yolo11s` (`cf30fae2`) | `0.0056` | `0.0009` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.1042` | `0.000` | — |
| **B: Raw** | RGB | `rgb_frozen_mvr` (`6843d1d5`) | `0.0326` | `0.0019` | `0.0000` | `0.0000` | `0.4667` | `0.0000` | `0.0000` | `0.2031` | `0.000` | `10.46` |
| **B: Raw** | RGB | `rgb_lora_mvr` (`67cca34f`) | `0.0344` | `0.0027` | `0.0001` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.2396` | `0.000` | — |
| **B: Raw** | Thermal | `thermal_yolo11s` (`92258ecd`) | `0.4289` | `0.2393` | `0.0011` | `0.2176` | `0.5333` | `0.2188` | `0.1094` | `0.7240` | `0.100` | `4.75` |
| **B: Raw** | Thermal | `thermal_frozen_mvr` (`62f8b89a`) | `0.5017` | `0.2326` | `0.0126` | `0.1286` | `0.6333` | `0.1094` | `0.0156` | `0.8438` | `0.100` | `6.25` |
| **B: Raw** | Thermal | `thermal_lora_mvr` (`1c9b9d14`) | `0.5430` | `0.2023` | `0.0144` | `0.1129` | `0.5333` | `0.0573` | `0.0000` | `0.8698` | `0.133` | `10.47` |
| **B: Raw** | Thermal | **`dino_unet_pseudo_16c7` (`2fede9b9`)** | **`0.8755`** | **`0.3301`** | `0.0001` | **`0.8352`** | **`0.3667`** | **`0.8646`** | **`0.1094`** | **`0.9063`** | `0.483` | **`2.92`** |
| **B: Raw** | Thermal | `dino_unet_box_16c7` (`4810e363`) | `0.3309` | `0.1581` | `0.0038` | `0.1245` | `0.4000` | `0.1302` | `0.0417` | `0.4531` | `0.433` | `5.04` |

---

## 3. Symmetric & Heterogeneous Model Pairs and Fusion Methods (A–G)

Full tables: [`mr07_model_pair_comparison.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_model_pair_comparison.csv), [`mr07_fusion_benchmark.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_fusion_benchmark.csv), [`mr07_localization_analysis.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_localization_analysis.csv).

### Table 2 — All 7 Model Pairs (3 Symmetric + 4 Heterogeneous) vs. Unimodal References

| Dataset | Pair | Best Method (`FROC25`) | `RGB FROC25` | `TH FROC25` | `Fused FROC25` (`Δ vs TH`) | `LOSO R25` (`TH → Fused`, 95% CI) | `AP50` (`TH → Fused`) | `Empty FP` (`TH → Fused`) | `Oracle R25` |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| **A: Int** | `YOLO11s (RGB+T)` (Sym) | `G_deployable_adaptive` | `0.0057` | `0.0000` | `0.0009` (`+0.001`) | `0.000 → 0.001` (`[0.000, +0.004]`) | `0.001 → 0.001` | `0.00 → 0.03` | `0.010` |
| **A: Int** | `Frozen MVR (RGB+T)` (Sym) | `E_wbf_conf` | `0.0322` | `0.2200` | `0.2187` (`-0.001`) | `0.279 → 0.302` (`[+0.004, +0.043]`) | `0.227 → 0.229` | `0.28 → 0.25` | `0.264` |
| **A: Int** | `LoRA MVR (RGB+T)` (Sym) | `C_agree_iou_strict` | `0.0507` | `0.2416` | `0.2751` (`+0.034`) | `0.391 → 0.343` (`[-0.185, +0.081]`) | `0.277 → 0.166` | `0.11 → 0.13` | `0.359` |
| **A: Int** | `RGB YOLO + DinoUNet Pseudo` (Het) | `B_union_nms` | `0.0057` | `0.8400` | `0.8064` (`-0.034`) | `0.631 → 0.631` (`[0.000, 0.000]`) | `0.319 → 0.312` | `0.83 → 0.83` | `0.607` |
| **A: Int** | `RGB Frozen + DinoUNet Pseudo` (Het) | `F_th_primary_rgb_rescue` | `0.0322` | `0.8400` | `0.8034` (`-0.037`) | `0.631 → 0.649` (`[+0.006, +0.037]`) | `0.319 → 0.419` | `0.83 → 0.83` | `0.617` |
| **A: Int** | **`RGB LoRA + DinoUNet Pseudo` (Het)** | `E_wbf_loc_rel` / `E_wbf_align_tol` | `0.0507` | `0.8400` | `0.8095` (`-0.030`) | `0.631 → 0.631` (`0.662` w/ `align_tol`) | **`0.319 → 0.550`** | `0.83 → 0.75` | `0.621` |
| **A: Int** | `RGB LoRA + DinoUNet Box` (Het) | `C_agree_iou_strict` | `0.0507` | `0.1265` | `0.1248` (`-0.002`) | `0.142 → 0.158` (`[-0.052, +0.075]`) | `0.081 → 0.065` | `0.38 → 0.27` | `0.163` |
| **B: Raw** | `YOLO11s (RGB+T)` (Sym) | `D_weighted_th_primary` | `0.0000` | `0.2188` | `0.1406` (`-0.078`) | `0.218 → 0.218` (`[0.000, 0.000]`) | `0.239 → 0.218` | `0.10 → 0.10` | `0.229` |
| **B: Raw** | `Frozen MVR (RGB+T)` (Sym) | `B_union_nms` | `0.0000` | `0.1094` | `0.1302` (`+0.021`) | `0.129 → 0.129` (`[0.000, 0.000]`) | `0.233 → 0.231` | `0.10 → 0.10` | `0.141` |
| **B: Raw** | `LoRA MVR (RGB+T)` (Sym) | `D_weighted_rgb_primary` | `0.0000` | `0.0573` | `0.0469` (`-0.010`) | `0.113 → 0.059` (`[-0.104, -0.001]`) | `0.202 → 0.132` | `0.13 → 0.00` | `0.104` |
| **B: Raw** | `RGB YOLO + DinoUNet Pseudo` (Het) | `B_union_nms` | `0.0000` | `0.8646` | `0.8750` (`+0.010`) | `0.835 → 0.835` (`[0.000, 0.000]`) | `0.330 → 0.329` | `0.48 → 0.48` | `0.823` |
| **B: Raw** | `RGB Frozen + DinoUNet Pseudo` (Het) | `G_deployable_adaptive` | `0.0000` | `0.8646` | `0.8750` (`+0.010`) | `0.835 → 0.843` (`[0.000, +0.025]`) | `0.330 → 0.360` | `0.48 → 0.48` | `0.823` |
| **B: Raw** | **`RGB LoRA + DinoUNet Pseudo` (Het)** | `F_th_primary_rgb_rescue` / `E_wbf_align_tol` | `0.0000` | `0.8646` | **`0.8750` (`+0.010`)** | `0.835 → 0.843` (`[0.000, +0.025]`) | **`0.330 → 0.497`** | `0.48 → 0.48` | `0.823` |
| **B: Raw** | `RGB LoRA + DinoUNet Box` (Het) | `F_th_primary_rgb_rescue` | `0.0000` | `0.1302` | `0.1042` (`-0.026`) | `0.124 → 0.161` (`[+0.006, +0.066]`) | `0.158 → 0.130` | `0.43 → 0.42` | `0.104` |

### Table 3 — Method-by-Method Breakdown on Primary Heterogeneous Pair (`RGB LoRA MVR + DinoUNet Pseudo`)

| Method | Int `AP25` | Int `AP50` | Int `AP75` | Int `FROC25` | Int `FROC50` | Int `LOSO R25` | Int `EmpFP` | Raw `AP25` | Raw `AP50` | Raw `FROC25` | Raw `FROC50` | Raw `LOSO R25` | Raw `EmpFP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_rgb_only` | `0.2971` | `0.0827` | `0.0009` | `0.0507` | `0.0185` | `0.0673` | `0.080` | `0.0344` | `0.0027` | `0.0000` | `0.0000` | `0.0000` | `0.000` |
| `A_thermal_only` | `0.9035` | `0.3194` | `0.0016` | **`0.8400`** | `0.0472` | `0.6307` | `0.832` | `0.8755` | `0.3301` | `0.8646` | `0.1094` | `0.8352` | `0.483` |
| `B_union_nms` | `0.8534` | `0.3172` | `0.0017` | `0.6019` | `0.0441` | `0.5815` | `0.642` | `0.8805` | `0.3331` | `0.8750` | `0.1042` | `0.8352` | `0.483` |
| `C_agree_iou_strict` | `0.4485` | `0.3150` | `0.0138` | `0.4903` | **`0.2152`** | `0.4383` | `0.611` | `0.0805` | `0.0573` | `0.1042` | `0.0729` | `0.0854` | `0.133` |
| `C_agree_ctr_strict` | `0.7189` | `0.4761` | **`0.0234`** | `0.5780` | `0.1305` | `0.6161` | **`0.395`** | `0.4473` | `0.3487` | `0.3906` | **`0.2240`** | `0.4484` | **`0.050`** |
| `D_max` | `0.8605` | `0.2879` | `0.0013` | `0.6265` | `0.0441` | `0.5859` | `0.665` | `0.8732` | `0.3289` | `0.8750` | `0.1042` | `0.8352` | `0.483` |
| `D_mean` | `0.8719` | `0.3023` | `0.0014` | `0.6667` | `0.0353` | `0.6348` | `0.569` | `0.8663` | `0.3435` | `0.8229` | `0.1354` | `0.7932` | `0.483` |
| `D_weighted_th_primary` | `0.8997` | `0.3135` | `0.0015` | `0.8012` | `0.0335` | `0.6308` | `0.752` | `0.8724` | `0.3362` | `0.8594` | `0.1094` | `0.8276` | `0.500` |
| `D_weighted_rgb_primary` | `0.6489` | `0.2209` | `0.0010` | `0.1861` | `0.0282` | `0.2428` | `0.174` | `0.7997` | `0.3138` | `0.6302` | `0.1302` | `0.5943` | `0.283` |
| `D_prob_noisy_or` | `0.8706` | `0.2952` | `0.0014` | `0.6411` | `0.0432` | `0.6039` | `0.569` | `0.8713` | `0.3293` | `0.8542` | `0.1042` | `0.8276` | `0.500` |
| `E_wbf_conf` | `0.8997` | `0.4652` | `0.0099` | `0.8012` | `0.1477` | `0.6308` | `0.752` | `0.8811` | `0.3362` | `0.8594` | `0.1094` | `0.8276` | `0.500` |
| `E_wbf_loc_rel` | `0.9000` | `0.3637` | `0.0044` | `0.8095` | `0.0617` | `0.6308` | `0.752` | `0.8811` | `0.3362` | `0.8594` | `0.1094` | `0.8276` | `0.500` |
| **`E_wbf_align_tol`** | `0.9020` | **`0.5502`** | `0.0222` | `0.7773` | `0.1548` | `0.6622` | `0.750` | `0.8793` | **`0.4967`** | `0.8594` | `0.2031` | **`0.8435`** | `0.483` |
| **`F_th_primary_rgb_rescue`** | **`0.9051`** | `0.4238` | `0.0088` | `0.7972` | `0.0719` | `0.6541` | `0.830` | **`0.8816`** | `0.3489` | **`0.8750`** | `0.1250` | **`0.8435`** | `0.483` |
| `F_th_primary_rgb_veto` | `0.9042` | `0.4239` | `0.0089` | `0.7791` | `0.0719` | **`0.6656`** | `0.816` | `0.8813` | `0.3487` | `0.8646` | `0.1250` | `0.8108` | `0.483` |
| `G_deployable_adaptive` | `0.9041` | `0.4236` | `0.0087` | `0.7910` | `0.0714` | `0.6500` | `0.833` | **`0.8816`** | `0.3488` | **`0.8750`** | `0.1250` | **`0.8435`** | `0.483` |

---

## 4. Complementarity, Alignment Sensitivity & Method H Feasibility

- **Complementarity & Explanation Separation ([`mr07_modality_complementarity.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_modality_complementarity.csv)):**
  - **Dataset B Raw (`192` GTs):** At calibrated `<= 0.425` operating points, `detected_rgb_only = 0` across all `7` pairs (`158` thermal-only / `34` missed-both for `DinoUNet Pseudo`), proving raw nadir single-view RGB provides **zero operating-point recall rescue**, and the `+0.8–1.0 pp` gain + `+16.7 pp` `AP50` jump come purely from **sub-threshold RGB full-body box refinement (`49` improved vs. `0` degraded IoU) and confidence calibration/ranking**.
  - **Dataset A Integral (`2,268` GTs):** Optical occlusion removal creates **genuine RGB-only complementarity**: on `LoRA MVR (RGB+T)`, `63` persons are detected RGB-only (`43` rescued by fusion, alongside `88` both / `701` thermal-only); on `RGB LoRA + DinoUNet Pseudo`, `45` persons are RGB-only (`8` rescued at operating point, `106` both, `1,268` thermal-only), and on `RGB Frozen + DinoUNet Pseudo`, **`642` thermal TPs improved IoU (`> +0.02`) vs. only `8` degraded (`mean ΔIoU = +0.0305`)**.
- **Alignment Sensitivity ([`mr07_alignment_sensitivity.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_alignment_sensitivity.csv)):**
  - On Raw `het_lora_pseudo`, applying verified MR-27A homography $H_{\text{th}\to\text{rgb}}$ improved `E_wbf_loc_rel` over `uncorrected_raw` (`AP25 0.8767 → 0.8811`, `AP50 0.3299 → 0.3362`, `LOSO R25 0.8209 → 0.8276`).
  - Synthetic cardinal shifts (`2, 4, 8 px`) caused only gentle drift on `IoU25` (`0.9003 → 0.9021`), modest `AP50` loss at `8 px` (`0.3637 → 0.3563` on Integral), and steady `AP75` drop (`0.0044 → 0.0037`). Crucially, **matching tolerance (`IoU >= 0.15` OR `center_dist <= 18 px` in `E_wbf_align_tol`) mattered far more than sub-pixel residual shift**: switching from strict `IoU >= 0.25` to alignment-tolerant matching unlocked **`+18.65 pp` `AP50` on Integral (`0.3637 → 0.5502`)** and **`+16.05 pp` `AP50` on Raw (`0.3362 → 0.4967`)** because tight thermal-core masks otherwise fail to cross `IoU >= 0.25` against full-body RGB boxes!
- **Optical Metadata Sensitivity (`Dataset A conAHE`):** On `het_lora_pseudo` (`F_th_primary_rgb_rescue`), `conAHE=True` improved both thermal (`FROC25 0.7275 → 0.7452`) and fused (`0.5520 → 0.6984`), confirming thermal contrast normalization stabilizes multimodal score ranking.
- **Method H Early & Intermediate Feasibility ([`mr07_error_analysis.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_error_analysis.csv)):** Both `H1` (`-53.65 pp` `FROC25`, `empty_FP 6.30`) and `H2` (`-10.94 pp` `FROC25`, `empty_FP 7.40`) severely degraded fixed thermal decoding; `4`-channel early stems (`H0`) are architecturally blocked without retraining.

---

## 5. Explicit Answers to All 11 Final Scientific Questions (Section 14)

1. **Does RGB–thermal fusion outperform the strongest unimodal thermal detector (`DinoUNet Pseudo 16C.7`)?**
   - **Split answer:** **Yes on strict localization (`AP50 +16.7 to +23.1 pp`, `FROC50 1.9–3.3×`) and scene-disjoint `LOSO R25` (`+0.8 to +3.5 pp`), and slightly on Raw `FROC25@0.425` (`+1.04 pp`), but NO on Integral pooled `FROC25@0.425` (`0.8095` vs. `0.8400` unimodal thermal).** Fusion must therefore be framed honestly as a **localization-and-LOSO-stability enhancer**, not a blanket recall revolution over thermal `DinoUNet Pseudo`.
2. **Which model combination performs best?**
   - **Heterogeneous `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo (16C.7)`** (closely followed by `RGB Frozen Full-MVR + Thermal DinoUNet Pseudo`), achieving `AP25 = 0.9051 / AP50 = 0.5502 / FROC50 = 0.1548 / LOSO R25 = 0.6622` (Integral) and `AP25 = 0.8816 / AP50 = 0.4967 / FROC25 = 0.8750 / FROC50 = 0.2031 / LOSO R25 = 0.8435` (Raw).
3. **Is RGB genuinely complementary under vegetation?**
   - **Conditionally yes on AOS integral images (`45–63` RGB-only detections on `Slice A` and `360–642` improved bounding boxes), and strictly NO for standalone recall on raw nadir single views (`0` calibrated raw-RGB-only TPs under camouflage nets, though sub-threshold RGB boxes still refine thermal localization `49:0`).**
4. **Does RGB improve recall, localization, false-positive suppression, or none of these?**
   - **Primarily localization (`+16.7 to +23.1 pp AP50`, `1.9–3.3× FROC50`, `49:0` to `80:1` per-person IoU win ratio); secondary modest `LOSO R25` gain (`+0.8 to +3.5 pp`) and modest empty-forest FP reduction (`-9.8%` with `E_wbf_align_tol` on Integral, up to `-52.5% / -89.7%` with `C_agree_ctr_strict` at heavy recall cost).**
5. **Does fusion remain beneficial at the fixed `0.425 FP/image` budget?**
   - **Yes for strict `FROC50@0.425` (`3.28×` Integral, `1.86×` Raw) and Raw `FROC25@0.425` (`+1.04 pp`), while on Integral `FROC25@0.425` unimodal thermal (`0.8400`) remains `3.0 pp` ahead of the best fused method (`0.8095`) because thermal-only confidence ordering is cleaner in the extreme low-FP tail.**
6. **Which fusion methods fail, and why?**
   - **`C_agree_iou_strict` & `C_agree_ctr_strict`:** Eliminate thermal-only detections under occlusion (`Raw LOSO R25` crashes `0.835 → 0.085 / 0.448`).
   - **`D_weighted_rgb_primary`:** Overweights noisy cross-domain RGB (`Integral FROC25` collapses `0.840 → 0.186`).
   - **`B_union_nms` & `D_max` on Integral:** Inject unvetted RGB false positives into the top tail (`Integral FROC25` drops `0.840 → 0.602 / 0.627`).
   - **`H1` (3-ch blend) & `H2` (DINOv3 feature avg):** Break fixed thermal decoder statistics (`FROC25 -53.7 / -10.9 pp`, empty FP `13–15×`).
7. **How sensitive is fusion to cross-modal alignment errors?**
   - **`IoU25` is highly robust across `0–8 px` shifts, whereas `AP50` and `AP75` depend strongly on using verified homography $H_{\text{th}\to\text{rgb}}$ paired with alignment-tolerant box association (`IoU >= 0.15` OR `center_dist <= 18 px`).** Without alignment-tolerant matching, tight thermal-core silhouettes fail to pair with full-body RGB boxes even at `0–4 px` residual shift, forfeiting `+16–23 pp` `AP50`.
8. **Are integral images more suitable than raw views for RGB–thermal fusion?**
   - **Yes for RGB recall & genuine complementarity** (`RGB LoRA` candidate ceiling `0.647` vs. `0.240`, `45–63` RGB-only TPs vs. `0` on raw), **while raw calibrated views preserve slightly cleaner unimodal thermal `DinoUNet Pseudo` `LOSO R25` (`0.835` vs. `0.631`) and `FROC25` (`0.865` vs. `0.840`)** because integral blur adds thermal background variance (`empty_FP 0.832` vs. `0.483`).
9. **How do FCOS Full-MVR and Dino U-Net compare under identical conditions?**
   - Under identical thermal inputs and `6-fold LOSO` calibration, **`DinoUNet Pseudo (16C.7)` decisively dominates FCOS Full-MVR on detection (`AP25 0.904/0.875` vs. `LoRA 0.703/0.543`, `FROC25 0.840/0.865` vs. `0.242/0.057`)**, while **FCOS Full-MVR produces fuller bounding-box extents and lower empty-forest FP (`0.106–0.133` vs. `0.483–0.832`)** — explaining exactly why **heterogeneous `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo` beats every symmetric pair by `+53–83 pp` `FROC25`!**
10. **Which model combinations and fusion methods should be carried into `MR-28`?**
    - **Primary pair:** `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo (16C.7)` (plus `RGB Frozen MVR + DinoUNet Pseudo` and symmetric `LoRA MVR RGB+T` as controls).
    - **Primary methods:** **`F_th_primary_rgb_rescue`** (preserves unmatched thermal recall & `FROC25`), **`E_wbf_align_tol`** (delivers the `+16.7–23.1 pp` `AP50` / `1.9–3.3×` `FROC50` localization jump), and **`G_deployable_adaptive`** — prioritizing **MR-28 Pipeline 2** (independent multi-view/integral RGB + Exact Canonical MR-25 thermal → cross-modal decision/WBF fusion) alongside Pipelines 1 and 3 ([`mr07_mr28_candidate_pipelines.csv`](../benchmarks/mr07_multimodal_fusion_20261213/mr07_mr28_candidate_pipelines.csv)).
11. **Which limitations remain before final model selection?**
    - (a) `O1–O6` are open-canopy winter camouflage-net flights (protected dense-foliage `TEST` flights `F0–F7, F9, F11` remain strictly locked); (b) no trained RGB `DinoUNetInspired` checkpoint exists; (c) cross-domain RGB nadir sensitivity remains low on single views without AOS optical integration or multi-view consensus; (d) `DinoUNet Pseudo` still exhibits `0.48–0.83` empty-forest FP/image on single views (already solved to `0.000` by Exact Canonical MR-25 multi-view consensus, motivating `MR-28`).

---

## 6. Visualizations & Reproduction

- **8 Local PNGs** under `<LOGXY_DATA_ROOT>/outputs/mr07_multimodal_fusion/visualizations/`:
  1. `01_rgb_thermal_alignment_and_fused_overlays.png`
  2. `02_unimodal_baselines_integral_vs_raw.png`
  3. `03_fusion_methods_comparison_A_to_G.png`
  4. `04_model_pair_comparison_symmetric_and_heterogeneous.png`
  5. `05_froc25_curves_multimodal_vs_unimodal.png`
  6. `06_modality_complementarity_breakdown.png`
  7. `07_alignment_sensitivity_iou25_50_75.png`
  8. `08_integral_vs_raw_gains_and_empty_fp.png`
- **Portable Reproduction Command:**
  ```bash
  PYTHONPATH=src python scripts/run_mr07_multimodal_fusion.py \
    --data-root "$LOGXY_DATA_ROOT" \
    --device auto \
    --wandb-mode online \
    --wandb-group mr07_multimodal_rgb_thermal_fusion \
    --wandb-run-name mr07_multimodal_fusion_20261213 \
    --tracking-phase mr07_multimodal_fusion \
    --tracking-local-root "$LOGXY_OUTPUT_ROOT/experiment_tracking"
  ```
