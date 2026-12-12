# MR-21 — Synthetic Aperture Anomaly Imaging (SAAI) for Through-Foliage SAR Detection

- **Date:** 2026-12-12
- **Work Item:** `MR-21` (Master Research Roadmap Priority `5B` / `P5B`; Weitefeld Nature Sci Data Zenodo `15848419` remains deferred/unacquired)
- **Primary Reference:** Nathan & Bimber (2023), *Synthetic Aperture Anomaly Imaging for Through-Foliage Target Detection*, *Remote Sensing* 15(18):4369, DOI [`10.3390/rs15184369`](https://doi.org/10.3390/rs15184369), [`arXiv:2304.13590`](https://arxiv.org/abs/2304.13590), Zenodo [`7867080`](https://zenodo.org/records/7867080)
- **W&B Run (Online):** [`jxg2kvgq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jxg2kvgq) (`mr21_saai_through_foliage_20261212`, project `logxy`, aggregate tables + native bar charts only; zero raw imagery/predictions uploaded)
- **Code & Tests:** [`src/forestpersons/mr21_saai.py`](../../src/forestpersons/mr21_saai.py), [`scripts/run_mr21_saai_through_foliage.py`](../../scripts/run_mr21_saai_through_foliage.py), [`tests/test_mr21_saai.py`](../../tests/test_mr21_saai.py)
- **Sanitized Repo Exports:** [`docs/benchmarks/mr21_saai_through_foliage_20261212/`](../benchmarks/mr21_saai_through_foliage_20261212/)
- **Cumulative Workbook (Local):** `LogXY_Benchmark_20261212_mr21.xlsx` (`65` sheets, extending MR-26B's `63`-sheet workbook with `MR21_SAAI_Audit_Synth` and `MR21_Sup_SAHI_Belongings`)
- **Scope & Guardrails:** Zero model retraining; zero protected `TEST` access (`test1376`, `protected_test900`, `AOS TEST F0–F7/F9/F11`, `ForestBelongings test.json`, `AIResQ` untouched); only official Zenodo `7867080` `Data.zip` (`123.3 MB`) acquired; exact canonical MR-25 preserved bit-for-bit (`FP32`, `center_scale`, `F_mv_consensus`, `baseline_length_scale=0.65`, feasibility-aware atomic LOSO calibration with zero silent fallback); pixel-level anomaly metrics strictly separated from person-detection SAR metrics; confirmed `person` boxes kept strictly separate from non-person belongings on `ForestBelongings`.

---

## 1. Executive Verdict: Does SAAI Add Practical SAR Value Beyond Exact MR-25?

**Core Answer — No for augmenting or replacing our strongest supervised multi-view thermal detector (`Exact Canonical MR-25 + DinoUNetInspired Pseudo-Mask 16C.7`), and Yes in two narrow operational niches (training-free thermal fallback / weak-detector boosting, and anomaly-guided selective `3×3` SAHI tile routing):**

1. **Exact canonical MR-25 remains unchallenged at the top of the thermal SAR benchmark.** Reproduced bit-for-bit on the `40` calibrated AOS `TRAIN+VALID` viewpoints (`192` confirmed person GTs + empty `F8/F10`), `DinoUNet Pseudo (16C.7)` + `Exact MR-25` achieves **`LOSO R25 = 0.9750`**, **`FP25 = 0.3333`**, **`R50 = 0.5514`**, **`pooled FROC25@0.425 = 0.9948` (`191/192`)**, **`AP25 = 0.9837`**, and **`empty_FP@sel = 0.000`** (`0/6` infeasible folds). Adding SAAI confidence reranking (`5a`/`5b`) or non-destructive candidate rescue (`6`) produces **`+0.0000` LOSO R25 gain** (`0.9750 → 0.9750`, `+1/-0` pooled TP at median threshold) while adding **`+416.21 ms/viewpoint`** overhead. Proposal-first SAAI gating (`7`) actively degrades `DinoUNet Pseudo` by **`-14.90 pp` LOSO R25** (`0.9750 → 0.8260`, `+1/-36` TPs) and raises empty-scene FPs (`0.000 → 0.450`) because anomaly maps miss low-contrast valid people.
2. **Continuous thermal SAAI (`D`) is a surprisingly strong training-free baseline — vastly superior to binary SAAI (`C`) and `integral → RX` (`B`), yet still `-19.7 pp` behind Exact MR-25.** On real calibrated AOS thermal imagery (using adapted 1D warm-target univariate RX, explicitly distinguished from genuine 3-band multispectral RX), `A_single_rx` and `B_integral_then_rx` are **100% infeasible** across all `6` LOSO folds (`R25 = 0.0000`, `infeas = 6`). Exact binary SAAI (`C`) reaches `LOSO R25 = 0.4510` (`AP25 = 0.8421`), whereas **continuous score integration (`D`) leaps to `LOSO R25 = 0.7780` (`+32.7 pp`), `FP25 = 0.4000`, `R50 = 0.7519`, `FROC25@0.425 = 0.8021`, `AP25 = 0.8981`** — outperforming standalone `Frozen/LoRA Full-MVR` and `Thermal YOLO11s` without a single trained weight, though suffering `0.400` empty-scene FP/img vs `0.000` for `Exact MR-25`.
3. **Anomaly ≠ Person: RGB RX strongly amplifies `ForestBelongings` false positives.** Across `214` non-TEST `ForestBelongings phase10d_development` RGB images (`27` confirmed `person` boxes across `22` images + `478` non-person belongings across `clothes`, `hat`, `shoes`, `gloves`, `bag`, `etc`), RGB RX fires at `p90 ≥ 0.50` on **`97.2%` of `clothes` (`mean = 0.9772`)** — *higher than `person` (`70.4%`)* — plus `63.9%` of `gloves`, `59.6%` of `shoes`, `46.7%` of `bag`, and `35.3%` of `hat`. Pure RGB RX alerts (`thr=0.50`) trigger `56.40` alerts/img (`1.509` belonging FP/img, `3.7%` person R25), and adding RX boost (`α=0.20`) to standalone supervised RGB detectors increases belonging FPs across **all 3 detectors**: `RGB YOLO11s` **`0.5701 → 0.8037` (`+41.0%`)**, `Frozen MVR` `1.2617 → 1.3925` (`+10.4%`), and `LoRA MVR` `1.2570 → 1.4019` (`+11.5%`).
4. **Approach 8 (Anomaly-Guided Selective SAHI) delivers a real compute-vs-FROC win on `3×3` tiling on high-altitude `POP dev200`, while `Full 2×2 + FF` still leads the overall Pareto frontier.** On `POP cal200 → dev200` (`542` GTs, `protected_test900` locked), `8_SAAI_Sel_3x3_top4_plus_FF` (`134.4 ms`, **`42.8%` faster** than `Full_3x3_plus_FF` `234.8 ms`) **beats `Full_3x3_plus_FF` on `FROC25@0.425` (`0.3579` vs `0.2970`, `+6.1 pp`) and `small_R25` (`0.2267` vs `0.2133`)** by skipping `5/9` cold background tiles; and `8_SAAI_Sel_2x2_top2_plus_FF` (`86.5 ms`, `25.2%` faster than `Full_2x2_plus_FF` `115.7 ms`) retains **`85.0%` of Full `2×2` FROC25 (`0.3856` vs `0.4539`, `+25.6 pp` over full-frame `0.1292`)**. However, `Full_2x2_plus_FF` (`115.7 ms`, `FROC25 = 0.4539`, `R25 = 0.5480`, `AP25 = 0.4832`) still achieves the highest absolute FROC25 when `+29 ms` budget is available, in part because full-frame CPU RX routing costs `16.09 ms/img`.

---

## 2. Official Zenodo `7867080` Archive Audit & Covariance Conditioning

Acquired only the authorized `Data.zip` archive from Zenodo [`7867080`](https://zenodo.org/records/7867080) (CC-BY) and audited it directly via `zipfile.ZipFile` (zero duplicate extraction):

- **Integrity:** `123,321,012` bytes (`117.61 MiB`, exact match to published size), MD5 `5a5514df086b3f953e517778d082dc4b` (exact match), SHA-256 `6e537d6bff77a4cb4eb3344a174b3fcf08eb57b118c01d7d426bf8e0ecdf0185`, ZIP CRC `100% OK`.
- **Contents (`139` files total):** `1` demo video (`Data/AOS.mp4`) + `6` **simulated RGB** forest scenarios (`{cloudy, sunny} × {300, 400, 500}` trees/ha), each containing `23` `512×512×3` PNGs: `single_images/1..10.png` (pre-warped RGB), `AD_on_integral/{integral.png, AD_on_integral.png}`, `SAAI/Rx_images/1..10.png` (exact binary `{0, 255}`, `2` unique values), and `SAAI/SAAI.png`.
- **Missing Assets (Explicitly Documented — Zero Labels Fabricated):**
  - `0` real field-experiment images in `Data.zip` (real forest flights discussed in Nathan & Bimber 2023 are absent from Zenodo `7867080`).
  - `0` thermal or genuine multispectral (>3-band) images.
  - `0` camera intrinsics, extrinsics, poses, or focal-plane metadata.
  - `0` target ground-truth masks, confirmed person bounding boxes, or empty/non-person control scenes.
  - The associated GitHub repository (`Rakesh-John/Synthetic-Aperture-Anomaly-Imaging-for-Through-Foliage-Target-Detection`) contains only `README.md` and `Data/` (**zero Python source code**).

### Exact Official SAAI Reproduction & Covariance Conditioning Audit

| Scenario (Simulated RGB) | `MAE(mean(Rx), SAAI)` (u8) | `MAE(mean(single), integral)` (u8) | Single `cond(Σ)` Raw (`ε=0`) | Single `cond(Σ)` (`ε=1e-3`) | Integral `cond(Σ)` Raw (`ε=0`) | Integral `cond(Σ)` (`ε=1e-3`) |
|---|---:|---:|---:|---:|---:|---:|
| `cloudy_density_300` | `0.4633` | `4.6909` | `573.84` | `26.72` | **`inf` (`λ_min=0.0`)** | `4.88` |
| `cloudy_density_400` | `0.3715` | `4.6909` | `593.19` | `27.38` | **`inf` (`λ_min=0.0`)** | `4.82` |
| `cloudy_density_500` | `0.2657` | `4.6109` | `551.83` | `25.81` | **`inf` (`λ_min=0.0`)** | `4.79` |
| `sunny_density_300` | `0.6741` | `17.0319` | `402.11` | `40.42` | **`inf` (`λ_min=0.0`)** | `14.12` |
| `sunny_density_400` | `0.5991` | `19.7840` | `384.66` | `39.15` | **`inf` (`λ_min=0.0`)** | `13.68` |
| `sunny_density_500` | `0.7144` | `19.7831` | `399.04` | `39.77` | **`inf` (`λ_min=0.0`)** | `13.84` |

- **Exact formula verification:** Averaging the `10` official binary `Rx_images` reproduces official `SAAI.png` within `0.27–0.71 / 255` MAE across all `6` scenes, confirming the published pipeline averages **thresholded binary single-view RX masks**.
- **Numerical conditioning warning:** Official `integral.png` images are numerically rank-deficient (`λ_min = 0.0`, unregularized `cond(Σ) = inf`), making ridge regularization (`ε = 1e-3`, reducing `cond_reg` to `4.79–14.12`) mandatory for stable RX inversion.
- **Unannotated RGB detector diagnostics** (`zenodo7867080_rgb_unannotated_diag.csv`): Fixed verified `RGB YOLO11s (train5000)`, `RGB Frozen Full-MVR`, and `RGB LoRA Full-MVR` were run on `single_images[5]` and `official_integral` solely as unannotated diagnostics (no person precision/recall claimed without verified GT).
- **Modality distinction:** Throughout MR-21, genuine 3-band RGB RX (`(x - μ)^T (Σ + εI)^{-1} (x - μ)`) is kept strictly distinct from single-band grayscale thermal univariate RX (`thermal_1d_abs` squared z-score and `thermal_1d_hot` positive squared z-score); artificial thermal colormaps are never treated as multispectral inputs.

---

## 3. Controlled Synthetic 3D AOS Diagnostics (Strict Pixel-Level Separation)

Using our calibrated `3×5` pinhole 3D AOS framework (`12` scenarios × `5` methods `A–E`, separate calibration and evaluation seeds, `2` eval seeds/scenario; `synthetic_saai_benchmark.csv`), we compared all five integration orders across vegetation density (`30%`, `55%`, `75%`), illumination (`shaded` vs `sunlit`), modality (`RGB 3-band` vs `Thermal 1-band`), camera pose error (`0.30 m / 0.7°`), non-person anomalous objects (bright blue tarp / hot rock), and empty forests:

| Scenario | Method | Target CNR | Pixel AUROC | Pixel AP | BG Anomaly Density | Non-Person Alert Rate |
|---|---|---:|---:|---:|---:|---:|
| `rgb_sparse_shaded` (30%) | `A_single_rx` | `7.89` | `0.9421` | `0.6609` | `0.0012` | `0.713` |
| `rgb_sparse_shaded` (30%) | `B_integral_then_rx` | `6.82` | `0.9981` | `0.5133` | `0.0067` | `1.000` |
| `rgb_sparse_shaded` (30%) | `C_binary_rx_then_integrate` | `22.12` | `0.9992` | `0.8048` | `0.0023` | `1.000` |
| `rgb_sparse_shaded` (30%) | `D_continuous_rx_then_integrate` | `44.16` | `0.9989` | `0.7059` | `0.0016` | `1.000` |
| `rgb_sparse_shaded` (30%) | `E_robust_diversity_weighted` | `22.08` | `0.9992` | `0.8279` | `0.0017` | `1.000` |
| `rgb_dense_shaded` (75%) | `A_single_rx` | `1.13` | `0.4479` | `0.1109` | `0.0011` | `0.355` |
| `rgb_dense_shaded` (75%) | `B_integral_then_rx` | `6.10` | `0.9867` | `0.4667` | `0.0081` | `1.000` |
| `rgb_dense_shaded` (75%) | `C_binary_rx_then_integrate` | `8.50` | `0.9897` | `0.4409` | `0.0015` | `0.603` |
| `rgb_dense_shaded` (75%) | `D_continuous_rx_then_integrate` | `11.48` | `0.9891` | `0.5360` | `0.0039` | `0.990` |
| `rgb_dense_shaded` (75%) | `E_robust_diversity_weighted` | `8.85` | `0.9848` | `0.5340` | `0.0020` | `0.759` |
| `rgb_dense_pose_err` (75%, `0.3m/0.7°`) | `C_binary_rx_then_integrate` | `2.46` | `0.8880` | `0.0784` | `0.0000` | `0.000` |
| `rgb_dense_pose_err` (75%, `0.3m/0.7°`) | `E_robust_diversity_weighted` | `2.33` | `0.8297` | `0.1277` | `0.0096` | `0.346` |
| `thermal_dense_shaded` (75%) | `A_single_rx` | `2.60` | `0.6031` | `0.1060` | `0.0007` | `0.255` |
| `thermal_dense_shaded` (75%) | `B_integral_then_rx` | `13.24` | `0.9831` | `0.6288` | `0.0038` | `0.991` |
| `thermal_dense_shaded` (75%) | `C_binary_rx_then_integrate` | `9.12` | `0.9658` | `0.5272` | `0.0018` | `0.582` |
| `thermal_dense_shaded` (75%) | `D_continuous_rx_then_integrate` | `20.46` | `0.9783` | `0.6018` | `0.0017` | `0.740` |
| `thermal_dense_pose_err` (75%, `0.3m/0.7°`) | `D_continuous_rx_then_integrate` | `6.96` | `0.9244` | `0.3862` | `0.0079` | `0.690` |

**Key Synthetic Takeaways:**
- Under dense `75%` foliage occlusion, multi-view anomaly integration (`C/D/E`) dramatically recovers pixel visibility (`RGB AUROC 0.4479 → 0.9897`, `CNR 1.13 → 11.48`; `Thermal AUROC 0.6031 → 0.9783`, `CNR 2.60 → 20.46`).
- **Two hard failure modes confirmed synthetically:** (i) every anomaly method fires heavily on **non-person anomalous objects** (`0.58–1.00` alert rate, including `0.97–1.00` on `thermal_empty_forest` with a hot rock!), and (ii) realistic camera pose errors (`0.30 m / 0.7°`) slash dense-canopy pixel AP from `0.53 → 0.07–0.13` (RGB) and `0.60 → 0.27–0.39` (thermal).

---

## 4. Real Calibrated AOS `TRAIN+VALID`: Approaches 1–7 vs. Exact Canonical MR-25

Evaluated on all `40` calibrated AOS `TRAIN+VALID` viewpoints (`O1–O6` positive + empty `F8/F10`, `192` confirmed person GTs; `N=16, R=5.5`, exact MR-18B focal planes, protected `TEST` strictly excluded) across all `6` verified thermal models using MR-26B-verified **Exact Canonical MR-25** (`FP32`, `projection_mode="center_scale"`, `method="F_mv_consensus"`, `baseline_length_scale=0.65`, `assoc_iou=0.25 / 18 px`, model-specific `conf_floor` & `rescue_thr`, and feasibility-aware exact atomic `6-fold LOSO` calibration flagging infeasible folds with zero silent fallback). Thermal SAAI overhead measured **`416.21 ms/viewpoint`** (5-method stack across `16` views).

### Table 4A: Headline Real AOS Results (`Budget ≤ 0.425 FP/image`, `aos_real_approaches_1_to_7.csv`)

| Model | Approach | LOSO R25 | LOSO FP25 | LOSO R50 | Pooled FROC25@0.425 | Pooled AP25 | Empty FP@sel | Infeas Folds | Rec / Lost TP vs MR-25 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure SAAI (`1D hot`, zero weights)** | `4: A_single_rx` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0199` | `0.000` | `6/6` | — |
| **Pure SAAI (`1D hot`, zero weights)** | `4: B_integral_then_rx` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.1359` | `0.000` | `6/6` | — |
| **Pure SAAI (`1D hot`, zero weights)** | `4: C_binary_rx_then_integrate` | `0.4510` | `0.3667` | `0.4427` | `0.4583` | `0.8421` | `0.350` | `0/6` | — |
| **Pure SAAI (`1D hot`, zero weights)** | **`4: D_continuous_rx_then_integrate`** | **`0.7780`** | `0.4000` | `0.7519` | **`0.8021`** | **`0.8981`** | `0.400` | `0/6` | — |
| **Pure SAAI (`1D hot`, zero weights)** | `4: E_robust_diversity_weighted` | `0.1981` | `0.2333` | `0.1913` | `0.2083` | `0.2182` | `0.800` | `0/6` | — |
| **Pure SAAI (`1D abs`, symmetric)** | `4: D_continuous_rx_then_integrate` | `0.5304` | `0.4000` | `0.5195` | `0.6094` | `0.6633` | `0.567` | `0/6` | — |
| **`DinoUNet Pseudo (16C.7)`** | `1: Supervised Single-View` | `0.8352` | `0.3667` | `0.4855` | `0.8229` | `0.8616` | `0.483` | `0/6` | `+1 / -39` |
| **`DinoUNet Pseudo (16C.7)`** | `2: Supervised Integral` | `0.8829` | `0.4333` | `0.5463` | `0.8854` | `0.8879` | `0.333` | `0/6` | `+1 / -25` |
| **`DinoUNet Pseudo (16C.7)`** | **`3: Exact Canonical MR-25`** | **`0.9750`** | **`0.3333`** | **`0.5514`** | **`0.9948`** | **`0.9837`** | **`0.000`** | **`0/6`** | **Baseline** |
| **`DinoUNet Pseudo (16C.7)`** | `5a: MR-25 + SAAI-D Rerank` | `0.9750` | `0.3333` | `0.5514` | `0.9948` | `0.9835` | `0.000` | `0/6` | `+1 / -0` |
| **`DinoUNet Pseudo (16C.7)`** | `5b: MR-25 + SAAI-C Rerank` | `0.9750` | `0.3333` | `0.5514` | `0.9948` | `0.9834` | `0.000` | `0/6` | `+1 / -0` |
| **`DinoUNet Pseudo (16C.7)`** | `6: MR-25 + SAAI-D Rescue` | `0.9750` | `0.3333` | `0.5514` | `0.9948` | `0.9836` | `0.000` | `0/6` | `+0 / -0` |
| **`DinoUNet Pseudo (16C.7)`** | `7: SAAI-D Proposals + Sup Verify` | `0.8260` | `0.3667` | `0.4877` | `0.8177` | `0.9187` | `0.450` | `0/6` | `+1 / -36` |
| **`MR-23 Arm C (Pseudo)`** | `3: Exact Canonical MR-25` | `0.9633` | `0.6000` | `0.4437` | `0.9740` | `0.9663` | `0.050` | `0/6` | Baseline |
| **`MR-23 Arm C (Pseudo)`** | `5a: MR-25 + SAAI-D Rerank` | **`0.9733`** | `0.5667` | `0.4504` | `0.9740` | `0.9677` | `0.067` | `0/6` | `+0 / -0` |
| **`DinoUNet Box (16C.7)`** | `3: Exact Canonical MR-25` | `0.1734` | `0.5000` | `0.1342` | `0.1719` | `0.4907` | `0.183` | `0/6` | Baseline |
| **`DinoUNet Box (16C.7)`** | `5b: MR-25 + SAAI-C Rerank` | `0.2328` | `0.5000` | `0.1787` | `0.2292` | `0.5144` | `0.183` | `0/6` | `+11 / -0` |
| **`DinoUNet Box (16C.7)`** | `7: SAAI-D Proposals + Sup Verify` | `0.3466` | `0.5333` | `0.1980` | `0.3073` | `0.5346` | `0.067` | `0/6` | `+38 / -9` |
| **`Frozen Full-MVR`** | `3: Exact Canonical MR-25` | `0.1339` | `0.5667` | `0.0648` | `0.1979` | `0.6132` | `0.000` | `0/6` | Baseline |
| **`Frozen Full-MVR`** | `7: SAAI-D Proposals + Sup Verify` | `0.3127` | `0.6333` | `0.1949` | `0.3490` | `0.6928` | `0.000` | `0/6` | `+26 / -0` |
| **`LoRA Full-MVR`** | `3: Exact Canonical MR-25` | `0.1049` | `0.5333` | `0.0640` | `0.0885` | `0.6374` | `0.000` | `0/6` | Baseline |
| **`LoRA Full-MVR`** | `7: SAAI-D Proposals + Sup Verify` | `0.2462` | `0.5667` | `0.1545` | `0.2865` | `0.6789` | `0.000` | `0/6` | `+36 / -0` |
| **`Thermal YOLO11s`** | `3: Exact Canonical MR-25` | `0.3777` | `0.5667` | `0.3509` | `0.4062` | `0.6365` | `0.050` | `0/6` | Baseline |
| **`Thermal YOLO11s`** | `5b: MR-25 + SAAI-C Rerank` | `0.3902` | `0.4000` | `0.3634` | `0.4219` | `0.6829` | `0.000` | `0/6` | `+3 / -0` |
| **`Thermal YOLO11s`** | `7: SAAI-D Proposals + Sup Verify` | `0.3985` | `0.4667` | `0.3625` | `0.4271` | `0.7215` | `0.100` | `0/6` | `+4 / -0` |

### Key Analytical Findings from Stage 3A
- **At the conservative `≤ 0.30` FP/image budget**, `DinoUNet Pseudo (16C.7)` + `Exact MR-25` remains identical (`0.9750 LOSO R25 / 0.3333 FP25 / 0.9948 FROC25@0.30 / 0.000 empty FP`), `Pure SAAI-D` drops to `0.6691 LOSO R25` (`FP25 = 0.3000`, `FROC25@0.30 = 0.6562`), `MR-23 Arm C` + `SAAI-C Rerank` edges up `+0.85 pp` (`0.9457 → 0.9542`), and `Thermal YOLO11s` + `SAAI-D Rerank` rises `+3.42 pp` (`0.3419 → 0.3761`, `FROC25@0.30 0.3698 → 0.4167`).
- **Why `E_robust_diversity_weighted` failed on real AOS (`0.1981`, `empFP = 0.800`):** Per-frame MAD normalization rescales empty-forest background noise (`F8/F10`) up into `[0, 1]`, producing high-confidence empty-scene false positives that force calibration thresholds up. Continuous percentile-normalized `D` avoids empty-frame noise amplification (`empFP 0.400`), though still far noisier than `Exact MR-25` (`0.000`).
- **Why `1D hot` beat symmetric `1D abs` (`0.7780` vs `0.5304`):** In thermal forest imagery, cold canopy shadows create strong negative z-score outliers; restricting to warm-target contrast (`max(0, z)^2`) suppresses cold shadows, though it remains an adapted thermal heuristic rather than multispectral RX.

---

## 5. Approach 8 — Anomaly-Guided Selective SAHI Tiling on `POP cal200 → dev200`

Evaluated on high-altitude single-frame thermal `POP` (`calibration200 → development200`, `542` GTs across `30/50/70 m`, `protected_test900` locked) across all `3` verified `DinoUNetInspired` checkpoints (`pop_approach8_selective_sahi.csv`). A cheap thermal anomaly map (`thermal_1d_hot`, `16.09 ms/img` unoptimized CPU) ranks overlapping `2×2` (`4` tiles) or `3×3` (`9` tiles) crops and routes only the top-`k` anomaly-active tiles through the `256×320` Dino U-Net decoder, merging detections with full-frame detections via WBF (so valid full-frame people are never discarded):

### Table 5A: `DinoUNet Pseudo (16C.7)` Selective vs. Full SAHI (`POP dev200`)

| Mode | Latency (ms/img) | Speedup vs Full Grid | GT Tile Coverage | Eval R25 | Eval FP25 | FROC25@0.425 | Small R25 (`<32²`) | AP25 | Empty FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_full_frame_256x320` | `24.4` | — | `1.000` | `0.1513` | `1.0500` | `0.1292` | `0.0000` | `0.1295` | `0.000` |
| `8_SAAI_Sel_2x2_top1_plus_FF` | `63.7` | `-44.9%` | `0.328` | `0.2823` | `1.0400` | `0.2491` | `0.0933` | `0.2560` | `0.000` |
| **`8_SAAI_Sel_2x2_top2_plus_FF`** | **`86.5`** | **`-25.2%`** | `0.697` | `0.4428` | `1.0650` | **`0.3856`** | `0.1333` | `0.3999` | `0.000` |
| **`8_SAAI_Sel_2x2_top3_plus_FF`** | **`109.4`** | `-5.4%` | `0.893` | `0.5037` | `1.1750` | **`0.4373`** | `0.1733` | `0.4656` | `0.000` |
| **`Full_2x2_plus_FF`** | **`115.7`** | `0.0%` | `1.000` | **`0.5480`** | `1.2200` | **`0.4539`** | `0.2000` | **`0.4832`** | `0.000` |
| `8_SAAI_Sel_3x3_top2_plus_FF` | `87.6` | `-62.7%` | `0.249` | `0.2399` | `0.9800` | `0.2196` | `0.1067` | `0.2162` | `0.000` |
| `8_SAAI_Sel_3x3_top3_plus_FF` | `111.0` | `-52.7%` | `0.373` | `0.3044` | `0.7550` | `0.2841` | `0.1733` | `0.2718` | `0.000` |
| **`8_SAAI_Sel_3x3_top4_plus_FF`** | **`134.4`** | **`-42.8%`** | `0.544` | `0.3801` | `0.7200` | **`0.3579`** | **`0.2267`** | `0.3372` | `0.000` |
| `8_SAAI_Sel_3x3_top6_plus_FF` | `181.2` | `-22.8%` | `0.847` | `0.3893` | `0.5000` | `0.3524` | `0.2133` | `0.4001` | `0.000` |
| `Full_3x3_plus_FF` | `234.8` | `0.0%` | `1.000` | `0.4170` | `0.6150` | `0.2970` | `0.2133` | `0.4309` | `0.000` |

- **Consistent across all 3 models:** On `dino_unet_box_mask`, `Sel_2x2_top2` (`85.6 ms`, `FROC25 = 0.3118`, `R25 = 0.4059`, `small_R25 = 0.1333`) actually **outperforms `Full_2x2_plus_FF`** (`114.8 ms`, `FROC25 = 0.2878`, `R25 = 0.3616`, `small_R25 = 0.0667`), and `Sel_3x3_top6` (`180.1 ms`, `FROC25 = 0.3063`) beats `Full_3x3_plus_FF` (`233.8 ms`, `0.2768`) by pruning cold background tiles that generate false alarms!
- **Honest engineering limitation:** Because our unoptimized CPU full-frame anomaly pass costs `16.09 ms/img` (vs `22.8 ms/tile` on MPS), `Full_2x2_plus_FF` (`115.7 ms`, `FROC25 = 0.4539`) stays the best overall `POP` operating point when latency allows; downsampling anomaly routing to `160×128` (`<1 ms`) would cut `Sel_2x2_top2` to `~71 ms` (`39%` faster than `Full_2x2`).

---

## 6. `ForestBelongings` Non-Person Confusion & False-Positive Analysis

Audited all `214` non-TEST `ForestBelongings phase10d_development` RGB images (`169` calibration + `45` development evaluation; `test.json` strictly untouched), matched to official `metadata/annotations/train.json`. **Crucially, `22` of the `214` images contain `27` confirmed `person` annotations alongside `478` non-person belongings (`143` clothes, `102` hat, `99` shoes, `72` gloves, `60` bag, `2` etc)** — confirming why `ForestBelongings` must never be treated as person-free negative data.

### Table 6A: Per-Category RGB RX Fire Rates (`forestbelongings_category_rx_rates.csv`)

| Category | Is Person? | Instances | Mean RX `p90` | Median RX `p90` | Frac `≥ 0.35` | Frac `≥ 0.50` | Frac `≥ 0.75` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`clothes`** | No | `143` | **`0.9772`** | `1.0000` | `0.9790` | **`0.9720`** | **`0.9720`** |
| `person` | **Yes** | `27` | `0.7765` | `1.0000` | `0.8889` | `0.7037` | `0.6296` |
| `gloves` | No | `72` | `0.6817` | `0.8040` | `0.7361` | `0.6389` | `0.5278` |
| `shoes` | No | `99` | `0.6467` | `0.6607` | `0.8182` | `0.5960` | `0.4141` |
| `bag` | No | `60` | `0.4937` | `0.4163` | `0.5333` | `0.4667` | `0.2500` |
| `hat` | No | `102` | `0.5186` | `0.3644` | `0.5490` | `0.3529` | `0.3039` |
| `background_p90` | No | `214` imgs | `0.2303` | `0.1816` | `0.0841` | `0.0327` | `0.0187` |

### Table 6B: Belonging-Confusion False Positives (`forestbelongings_detector_confusion.csv`)

| Method | Threshold | Alerts/Img | Confirmed Person R25 (`27` GTs) | Belonging FP/Img (Total) | Non-Person-Img FP/Img (`192` Imgs) | Breakdown (`clothes/bag/hat/shoes/gloves`) |
|---|---:|---:|---:|---:|---:|---|
| `4: Pure RGB RX Alerts` | `0.50` | `56.402` | `0.0370` | **`1.5093`** (`323`) | `56.438` | `139 / 32 / 31 / 67 / 54` |
| `4: Pure RGB RX Alerts` | `0.75` | `31.276` | `0.0370` | **`1.3692`** (`293`) | `30.328` | `139 / 22 / 25 / 59 / 48` |
| **`RGB YOLO11s` (Standalone)** | `0.04` | `1.037` | `0.1111` | **`0.5701`** (`122`) | **`1.052`** | `34 / 15 / 25 / 31 / 17` |
| `RGB YOLO11s + RX Boost (α=0.20)` | `0.04` | `2.047` | `0.1852` | **`0.8037`** (`172`, **`+41.0%`**) | `2.042` (`+94%`) | `52 / 23 / 32 / 41 / 24` |
| `RGB Frozen Full-MVR` (Standalone) | `0.59` | `2.075` | `0.2593` | `1.2617` (`270`) | `2.073` | `100 / 33 / 55 / 48 / 33` |
| `RGB Frozen MVR + RX Boost (α=0.20)` | `0.59` | `2.486` | `0.3333` | `1.3925` (`298`, `+10.4%`) | `2.391` | `122 / 33 / 55 / 50 / 37` |
| `RGB LoRA Full-MVR` (Standalone) | `0.59` | `2.070` | `0.2593` | `1.2570` (`269`) | `2.057` | `98 / 32 / 54 / 48 / 36` |
| `RGB LoRA MVR + RX Boost (α=0.20)` | `0.59` | `2.561` | `0.3333` | `1.4019` (`300`, `+11.5%`) | `2.443` | `123 / 33 / 57 / 48 / 38` |

**Interpretation:** Discarded jackets, shirts, gloves, shoes, and bags share the exact artificial color-contrast signature that RX/SAAI rewards in RGB forest imagery. Boosting supervised RGB detectors with RX pulls belonging candidates over threshold across every detector (`+41%` belonging FPs and `+94%` non-person-image FPs on `RGB YOLO11s`), proving anomaly scores must **never** be used as standalone person alerts or uncalibrated RGB confidence boosters.

---

## 7. Visualizations & Reproducibility

All `8` programmatic local visualizations were saved outside Git under `<LOGXY_OUTPUT_ROOT>/mr21_saai_through_foliage/visualizations/`:
1. `01_zenodo_saai_original_vs_integral_and_rx.png` — Official Zenodo `7867080` single RGB, integral, `AD_on_integral`, official `SAAI`, and our reproduced binary SAAI across `300/400/500` trees/ha.
2. `02_synthetic_saai_methods_and_nonperson_alert.png` — Synthetic 3D AOS (`75%` shaded RGB) showing `A–E` maps alongside true person vs non-person anomalous object masks.
3. `03_aos_thermal_saai_maps_vs_mr25.png` — Real calibrated AOS thermal (`O6` positive + `F8` empty) comparing single view, GLV integral, thermal SAAI-D alerts, and exact canonical MR-25.
4. `04_aos_approaches_1_to_7_froc_comparison.png` — Real AOS `LOSO R25` and `Pooled FROC25@0.425` across Approaches `1–7` and all `6` verified thermal models.
5. `05_aos_saai_recovered_vs_lost_and_per_scene.png` — Per-scene `O1–O6` LOSO R25 breakdown comparing `Exact MR-25`, `MR-25 + SAAI-D Rerank/Rescue`, and `Pure SAAI-D`.
6. `06_pop_selective_sahi_pareto_latency_vs_froc.png` — `POP dev200` latency vs `FROC25@0.425` and `small_R25` Pareto frontier across full-frame, selective top-`k`, and full `2×2`/`3×3` SAHI.
7. `07_forestbelongings_nonperson_confusion.png` — Per-category `ForestBelongings` RX fire rates, belonging FP/img comparison, and qualitative failure panel (`0` persons, `0` YOLO alerts, multiple RX alerts on belongings).
8. `08_mr21_recall_vs_density_and_compute_summary.png` — Vegetation density (`30/55/75%`) pixel AUROC sensitivity across `RGB` and `Thermal` methods `A–E`.

### Exact Reproduction Commands

```bash
PYTHONPATH=src python -m pytest -q tests/test_mr21_saai.py

PYTHONPATH=src python scripts/run_mr21_saai_through_foliage.py \
  --data-root "$LOGXY_DATA_ROOT/.." \
  --device auto \
  --wandb-mode online \
  --wandb-group mr21_saai_through_foliage \
  --wandb-run-name mr21_saai_through_foliage_20261212 \
  --tracking-phase mr21_saai_through_foliage
```

### Recommended Next Steps (Stopped Here per Scope)
- **Keep Exact Canonical MR-25 (`DinoUNet Pseudo 16C.7`, FP32, `center_scale`, `F_mv_consensus`, `scale=0.65`)** as the primary calibrated multi-view thermal SAR architecture — do **not** add SAAI reranking/gating on top of it.
- **On high-altitude single-frame thermal imagery (`POP`):** deploy `Full_2x2_plus_FF` (`115.7 ms`) or, under tight latency budgets, downsampled (`<2 ms`) anomaly-guided selective `2×2 top-2` / `3×3 top-4` SAHI.
- **Deferred (not started):** `MR-19` (`arXiv:2606.19985`, still blocked on public code), `trACT`, `MR-22`, full Weitefeld (`Zenodo 15848419`), full `WiSARDv1`, and cluster full-dataset training (`MR-09`–`MR-11`).
