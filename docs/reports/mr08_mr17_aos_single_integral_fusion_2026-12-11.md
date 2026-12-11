# MR-08 / MR-17 — AOS Single vs. Integral Thermal Detection and Single + Integral Fusion

**Date:** 2026-12-11  
**Roadmap IDs:** `MR-08` (AOS single vs. integral benchmark) & `MR-17` (Single + Integral fusion — Youssef & Bimber 2024)  
**Status:** `completed_zero_shot_and_scene_cal` (zero retraining; protected AOS `TEST` split strictly untouched)  
**Hardware:** Apple MacBook Pro M4 (16 GB unified memory, PyTorch MPS + CPU reference parity; `.venv-dinov3` & `.venv-yolo`)  
**Online W&B Run:** [`ok4uq5oa`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ok4uq5oa) (`project=logxy`, `group=mr08_mr17_aos_single_integral_fusion`; 5 structured aggregate tables + 4 native bar charts; zero raw images, datasets, checkpoints, or raw predictions uploaded)  
**Version-Controlled Benchmark Exports:**
- [`docs/benchmarks/mr08_mr17_aos_single_integral_fusion_2026-12-11.json`](../benchmarks/mr08_mr17_aos_single_integral_fusion_2026-12-11.json)
- [`docs/benchmarks/mr08_mr17_aos_single_integral_fusion_2026-12-11.csv`](../benchmarks/mr08_mr17_aos_single_integral_fusion_2026-12-11.csv)
- [`docs/benchmarks/mr08_mr17_paired_scene_deltas_2026-12-11.csv`](../benchmarks/mr08_mr17_paired_scene_deltas_2026-12-11.csv)
- [`docs/benchmarks/mr08_mr17_scene_disjoint_cal_2026-12-11.csv`](../benchmarks/mr08_mr17_scene_disjoint_cal_2026-12-11.csv)  
**Local Outputs (outside Git):** `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/` (7 visualization PNGs under `visualizations/`, aligned image crops, and 43-sheet cumulative workbook `LogXY_Benchmark_20261211_mr08_mr17.xlsx`)

---

## 1. Executive Summary

Following **MR-18 Stage 18A** (which showed DINOv3-based thermal models retain detection sensitivity on AOS integral images while suffering near-zero `AP75`), this experiment tested whether combining sharp single-view thermal frames (`SARAOS/img`) with occlusion-suppressed AOS integral frames (`SARAOS/AOS`) — via both a simple aligned blend (`0.5/0.5`) and an adapted thermal-only version of **Youssef & Bimber (2024)** VGG19 + Tikhonov saliency fusion — improves person detection and high-IoU localization without retraining any detector.

Across **80 label-free FFT phase-cross-correlation-aligned matched pairs** spanning all **8 non-TEST scenes** (`TRAIN/O1–O5`, `VALID/O6` = `60` positive pairs / `418`–`419` person boxes; `TRAIN/F8`, `TRAIN/F10` = `20` empty negative controls; protected `TEST` split `F0–F7` strictly untouched):

1. **Positive result vs. integral-only (`B_integral`) & naive blend (`C_simple`):** Adapted Bimber fusion (`D_bimber_fusion`) beat pure integral (`B_integral_thermal`) and naive `0.5/0.5` blending (`C_simple_fusion`) decisively across all three bounding-box detectors:
   - **`Thermal Frozen Full-MVR` (`0.61`):** `AP 0.1167 → 0.2102` (`+0.0935`), `AP75 0.0390 → 0.0756` (`1.94×`), `Recall 0.3158 → 0.4617` (`+61` net TPs: `93` recovered / `32` lost), `FP/img 1.188 → 0.662` (`5/6` positive scenes improved in `AP` and `Recall`).
   - **`Thermal LoRA Full-MVR` (`0.58`):** `AP 0.1498 → 0.2493` (`+0.0995`), `AP75 0.0490 → 0.0929` (`1.90×`), `Recall 0.3923 → 0.6196` (`+95` net TPs: `110` recovered / `15` lost), `FP/img 1.113 → 0.787` (`4/6` scenes improved in `AP`, `5/6` in `Recall`).
   - **`Thermal YOLO11s` (`0.02`):** Rescued from complete integral collapse (`0` TPs on `B_integral`) to `158` TPs (`AP 0.0005 → 0.0512`, `AP50 0.0031 → 0.3050`, `Recall 0.0000 → 0.3780`, `6/6` scenes improved), though at high `FP/img` (`2.750`; `3.700` on empty controls) and `AP75 ~0.000`.
   - Naive `C_simple_fusion (0.5/0.5)` consistently **degraded** box detectors relative to `A_single_thermal` (`Frozen 1/6+`, `LoRA 1/6+`, `YOLO11s 0/6+`), showing that unguided pixel averaging blurs sharp thermal edges without recovering saliency.
2. **Critical negative & mixed findings (honest scientific boundaries):**
   - **Strongest overall single baseline beats fusion on strict high-IoU localization and low-FP operating budgets:** On `Thermal LoRA Full-MVR` (the strongest detector overall), **`A_single_thermal` still beat `D_bimber_fusion` on `AP75` (`0.1039` vs. `0.0929`)**, **`FROC50@0.425` (`0.4057` vs. `0.2273`)**, **`FROC75@0.425` (`0.0382` vs. `0.0263`)**, and **6-fold scene-disjoint LOSO calibration** (`Recall 0.2999 @ FP 0.433` vs. `0.1974 @ FP 0.450`), because additive high-pass saliency boosts bright background clutter as well as people (`FP/img 0.637 → 0.787`, `empty FP 0.350 → 0.400`).
   - **`DinoUNetInspired (Phase 16C.7)` preferred pure `B_integral_thermal`:** Both `C_simple` and `D_bimber` **hurt** `DinoUNetInspired` relative to `B_integral` (`AP 0.0503 → 0.0382`, `Recall 0.5646 → 0.5215`, `-18` net TPs, `FP/img 3.650 → 3.837`, `AP75 0.0000`, `0/6` LOSO folds within `<=0.425` FP/img). Only COCO-small recall improved (`0.650 → 0.750`).
   - **Scene-visibility caveat (`O1–O6` vs. locked `TEST`):** The `TRAIN+VALID` positive scenes `O1–O6` are winter flights with largely open canopy where single-view thermal frames already show clear people (`A_single` outperforms `B_integral` on `Frozen`, `LoRA`, and `YOLO11s`). Under dense foliage (such as the locked `TEST` scenes `F0–F7`), integral suppression plays a stronger role; therefore, these `TRAIN+VALID` results must **not** be extrapolated to claim single frames outperform integral frames under heavy summer foliage.
   - **Cost:** Adapted Bimber fusion adds `72.60 ms/img` on MPS (`C_simple` adds `0.75 ms/img`), and raw `SARAOS/img` vs. `SARAOS/AOS` frames are **not** pixel-aligned out of the box (raw median GT IoU `0.037–0.167`) and require explicit geometric registration (`9.35 ms/frame` FFT PCC).

---

## 2. Verified Findings from the Three Reference Papers

### 2.1 Youssef & Bimber (2024) — *Fusion of Single and Integral Multispectral Aerial Images*
- **Citation & Release:** *Remote Sensing* 2024, 16(4), 673 (`https://doi.org/10.3390/rs16040673`); MIT-licensed code `Zenodo 10450971/Code.zip` (`18.84 MB`, verified MD5 `dc1c85ec254fd19c9a6c40ceedc85f28`); qualitative demo data `Zenodo 10210035/Data.zip` (`7.87 MB`, verified MD5 `943033b67248e88ff47365036a89d9a7`).
- **Verified Method (from `Code/fusion_model.py` and `Code/fusion_eval.py`):**
  - **Zero learned fusion parameters:** Uses a frozen ImageNet-pretrained `VGG19` (`features[2]` and `features[7]` — `relu1_2` and `relu2_2`, stride factors `unit=[1, 2]`) to compute L1-norm saliency maps smoothed by a `3×3` box average, paired with a deterministic Tikhonov low-pass / high-pass image decomposition (`lda=5, npad=16`, originally via `sporco.signal.tikhonov_filter`).
  - **Exact 3-input multispectral requirement:** Expects **three already pixel-registered `512×512` inputs**: (1) single RGB image (`vis`), (2) thermal integral image (`ir`), and (3) RGB integral image (`Integral`). No geometric registration exists inside the released code.
  - **Fusion equation:** Softmax-normalized VGG saliency weights blend detail layers while the base fusion outputs an additive composite `W_in * Integral + vis + (W_ir * ir + ir_high)` clipped to `[0, 255]`.
  - **Original code constraints & evaluation:** `Code/fusion_model.py` hardcodes `.cuda()` (and instantiates an unused `resnet50`). Original paper evaluation used **image-quality metrics only** (`MI`, `VIF`, `PSNR`, `SSIM`) on 6 demo scenes (`Data.zip` contains zero person bounding-box annotations).

### 2.2 Schedl, Kurmi & Bimber (2020) — *Search and Rescue with Airborne Optical Sectioning*
- **Citation & Release:** *Nature Machine Intelligence* 2020, 2, 783–790 (`https://doi.org/10.1038/s42256-020-00261-3`); `Zenodo 4024677/YOLO.zip` (`7.96 GB`, verified MD5 `f803a9af420f54944e18ca6a4ef5917c`, audited directly via `zipfile.ZipFile` without duplicate extraction to preserve local disk headroom).
- **Verified Archive & Evaluation Structure (from `YOLO/evaluate.m` and archive directory inspection):**
  - `SARAOS/img` contains single-view thermal frames (`53,266` `TRAIN`, `7,648` `VALID`, `6,032` `TEST`; `512×512` grayscale at `rot000`; rotated variants cropped e.g. `422×422`) with per-frame Darknet YOLO `.txt` person bounding-box labels.
  - `SARAOS/AOS` contains integral thermal images (`TRAIN` scenes `O1–O5`, empty `F8`/`F10`; `VALID` scene `O6`; locked `TEST` scenes `F0–F7`, `F9`, `F11`).
  - **Published YOLOv3-SPP protocol boundary:** `YOLO/results/SARAOS/{AOS,img}/{AHEtrain,noAHE}/*_test.json` contain precomputed Darknet YOLOv3-SPP detections **exclusively on the 10 `TEST` scenes** (`20` integral entries and `6,032` single-frame entries), evaluated in `evaluate.m` at **`IoU = 0.25`** with a **`5 px` image-border detection filter** (reporting `96%` precision / `93%` recall on AOS vs. `25%` precision / `50%` recall on single frames). Because YOLOv3-SPP was trained on `TRAIN`, validated on `VALID`, and only supplies `TEST` predictions — while our `TEST` split remains strictly locked — published YOLOv3-SPP `TEST` numbers are documented as an **in-domain `TEST`-only reference (`IoU=0.25`)** and are **not** directly mixed with our `TRAIN+VALID` zero-shot COCO `IoU=0.50:0.95` results.

### 2.3 Kurmi, Schedl & Bimber (2022) — *Combined Person Classification with Airborne Optical Sectioning*
- **Citation:** *Scientific Reports* 2022, 12, 5804 (`https://doi.org/10.1038/s41598-022-07733-z`).
- **Verified Distinction:** Combines multi-frame person detections across overlapping `512×512` (`43.10°` FoV) AOS integral images (`86.0–92.2%` AP in-domain) rather than performing pixel-level single-view + integral image fusion.

---

## 3. Dataset & Geometric Alignment Audit (`TRAIN` + `VALID` Only; `TEST` Locked)

### 3.1 Verification That Raw `SARAOS/img` and `SARAOS/AOS` Are NOT Aligned
Inspecting raw `(x, y)` bounding-box overlap between `rot000` single-view thermal frames (`SARAOS/img`) and canonical `fpH0.00_tX0.00_tY0.00_rot000` integral frames (`SARAOS/AOS`) across `O1–O6` confirmed that **matching scene names and `rot000` orientation do not guarantee spatial alignment**:
- Raw unaligned median box IoU across `O1–O6` was only **`0.037–0.167`** (`13–40 px` translational offset along the drone flight trajectory, while person box scale ratio remained `0.99–1.00`).
- Blindly fusing raw single and integral images or transferring bounding boxes between them without geometric registration would corrupt both images and labels.

### 3.2 Label-Free FFT Phase Cross-Correlation Alignment & Independent Post-Hoc Audit
Using **label-free** FFT phase cross-correlation (`skimage.registration.phase_cross_correlation`, strictly zero use of ground-truth boxes during alignment or frame selection), we scanned all **`3,079` `rot000` single frames** across the 8 `TRAIN+VALID` scenes in **`28.80 s`** (`9.35 ms/frame`), required `overlap >= 0.70`, and selected the **top 10 temporally spaced (`stride >= 3`) frames per scene** = **`80` matched pairs** (`60` positive `O1–O6`, `20` empty `F8`/`F10`). Common-overlap lossless integer cropping preserved native `SARAOS/img` boxes for `A_single` and native `SARAOS/AOS` boxes for `B_integral`/`C_simple`/`D_bimber` (plus an explicit `single_gt_sensitivity_check` evaluating `C` and `D` against native single-frame boxes).

| Split / Scene | Type | Scanned `rot000` | Eligible (`ov≥0.70`) | Selected Pairs | Med. NCC | Med. Overlap | Raw Unaligned Med. IoU | Post-Alignment Med. IoU | Post-Alignment Med. Err (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TRAIN/O1` | Positive | 370 | 148 | 10 | 0.883 | 0.856 | 0.167 | **0.824** | **2.44** |
| `TRAIN/O2` | Positive | 364 | 111 | 10 | 0.905 | 0.803 | 0.094 | **0.880** | **1.40** |
| `TRAIN/O3` | Positive | 414 | 198 | 10 | 0.846 | 0.817 | 0.037 | **0.781** | **3.33** |
| `TRAIN/O4` | Positive | 382 | 121 | 10 | 0.778 | 0.832 | 0.064 | **0.829** | **2.80** |
| `TRAIN/O5` | Positive | 406 | 135 | 10 | 0.730 | 0.797 | 0.070 | **0.920** | **0.98** |
| `VALID/O6` | Positive | 386 | 188 | 10 | 0.726 | 0.817 | 0.064 | **0.757** | **3.46** |
| `TRAIN/F8` | Empty | 358 | 183 | 10 | 0.271* | 0.898 | n/a | n/a | n/a |
| `TRAIN/F10` | Empty | 399 | 292 | 10 | 0.834 | 0.949 | n/a | n/a | n/a |
| **Total** | **8 non-TEST** | **3,079** | **1,376** | **80** | — | — | **0.037–0.167** | **0.757–0.920** | **0.98–3.46** |

*\*`TRAIN/F8` is a low-contrast empty-forest scene, explaining lower NCC (`0.271`) despite high overlap (`0.898`).*

---

## 4. Original Youssef & Bimber (2024) Reproduction Status

We ported `Code/fusion_model.py` cleanly to CPU/MPS/CUDA in [`src/forestpersons/aos_fusion.py`](../../src/forestpersons/aos_fusion.py), replacing the unavailable `sporco` dependency with an exact closed-form 2D symmetric-padded Fourier Tikhonov solver (`tikhonov_lowpass_highpass`) and vectorizing the saliency upsampling loop (`fusion_strategy_new_vectorized`, verified to `<1e-12` numerical parity in unit tests).

### 4.1 Exact 3-Channel Reproduction on Official `Data.zip` / `Code/results/Fusion/{1..6}.png`

| Demo | MPS `PSNR` (dB) | MPS `SSIM` | MPS `MAE` (0–255) | MPS `MI` (Pred / Off.) | CPU `PSNR` (dB) | CPU `SSIM` | MPS `ms` | CPU `ms` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Demo 1 | 35.43 | **0.9868** | 2.16 | 1.201 / 1.143 | 35.50 | **0.9870** | 372.1* | 501.6 |
| Demo 2† | 11.05 | 0.4338 | 65.83 | 0.944 / 1.889 | 11.03 | 0.4344 | 189.8 | 487.5 |
| Demo 3 | 35.14 | **0.9762** | 2.97 | 1.187 / 1.020 | 35.42 | **0.9765** | 156.4 | 492.7 |
| Demo 4 | 19.54 | 0.8619 | 21.42 | 1.268 / 1.732 | 20.47 | 0.8771 | 166.3 | 484.8 |
| Demo 5 | 34.59 | **0.9524** | 2.89 | 2.033 / 1.766 | 34.68 | **0.9522** | 154.7 | 446.7 |
| Demo 6 | 26.81 | **0.9279** | 9.89 | 0.729 / 1.118 | 29.41 | **0.9470** | 144.8 | 488.9 |
| **Mean** | — | — | — | — | — | — | **197.4** | **483.7** |

*\*Demo 1 MPS latency includes one-time MPS shader warmup; steady-state demos 2–6 run at `145–190 ms/img` (`512×512` 3-channel).*  
*†Demo 2 discrepancy (`11.05 dB`) was traced directly to `Code/results/Fusion/2.png` being saved from a different non-additive variant (its mean intensity is lower than input `vis`, whereas the published `fusion_model.py` formula is strictly additive `W_in*Integral + vis + ...`).*

### 4.2 Explicit Separation: Exact 3-Channel Reproduction vs. Thermal-Only Adaptation
Because `SARAOS` provides **thermal-only** single and integral frames (no paired single RGB + RGB integral), our detection experiments evaluate a **clearly separated 2-input thermal adaptation** (`BimberVGG19FusionEngine.fuse_thermal_single_and_integral`):
- Decomposes the aligned single thermal frame (`single_th`, replicated to 3 channels for VGG19) and aligned integral thermal frame (`integral_th`) via identical Tikhonov `lda=5, npad=16` low-pass/high-pass filtering and identical VGG19 `features[2]`/`features[7]` L1 saliency weighting (`unit=[1, 2]`), combining base + saliency-weighted detail layers cleanly into a single 8-bit thermal image (`72.60 ms/img` on MPS at aligned crop resolution).
- This adaptation is **never** presented as an exact 3-channel RGB+IR reproduction of Youssef & Bimber (2024).

---

## 5. Single vs. Integral vs. Fused Detection Comparison (`80` Matched Pairs)

All four thermal checkpoints were verified by SHA-256 before inference (`Frozen 62f8b89a...`, `LoRA 1c9b9d14...`, `YOLO11s 92258ecd...`, `DinoUNet 16C.7 2fede9b9...`) and evaluated with **zero retraining** and **locked source thresholds** (`0.61`, `0.58`, `0.02`, `0.99` with `mask_thr=0.30, min_area=64, agg=p90`).

### 5.1 Source-Locked Zero-Shot Benchmark (`60` Positive Pairs + `20` Empty Negative Controls)

| Model (Thr) | Representation | GT Frame | `AP` | `AP50` | `AP75` | `AR@100` | `Recall` | `R_small` | `Prec` | `F1` | `FP/img` | `EmpFP` | `TP IoU` | `FROC50@0.425` | `FROC75@0.425` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frozen MVR** (`0.61`) | `A_single` | native (419) | 0.1891 | 0.5834 | 0.0615 | 0.3315 | 0.4272 | 0.118 | 0.7817 | 0.5525 | **0.625** | **0.150** | 0.699 | **0.3007** | 0.0286 |
| Frozen MVR | `B_integral` | native (418) | 0.1167 | 0.3619 | 0.0390 | 0.2823 | 0.3158 | 0.000 | 0.5815 | 0.4093 | 1.188 | 0.650 | 0.698 | 0.0478 | 0.0048 |
| Frozen MVR | `C_simple` | native (418) | 0.1662 | 0.4848 | 0.0628 | 0.3179 | 0.4019 | 0.100 | 0.7273 | 0.5177 | 0.787 | **0.150** | 0.707 | 0.1459 | **0.0311** |
| Frozen MVR | **`D_bimber`** | native (418) | **0.2102** | **0.5965** | **0.0756** | **0.3548** | **0.4617** | 0.117 | **0.7846** | **0.5813** | 0.662 | **0.150** | **0.710** | 0.1938 | 0.0215 |
| *Frozen MVR* | *`D_bimber`* | *SingleGT (419)* | *0.2048* | *0.6024* | *0.0881* | *0.3506* | *0.4678* | *0.162* | *0.7967* | *0.5895* | *0.625* | *0.150* | *0.707* | *0.2005* | *0.0263* |
| **LoRA MVR** (`0.58`) | `A_single` | native (419) | 0.2359 | **0.6733** | **0.1039** | 0.3716 | 0.5060 | 0.103 | **0.8061** | 0.6217 | **0.637** | 0.350 | 0.705 | **0.4057** | **0.0382** |
| LoRA MVR | `B_integral` | native (418) | 0.1498 | 0.4406 | 0.0490 | 0.3141 | 0.3923 | 0.017 | 0.6482 | 0.4888 | 1.113 | 0.450 | 0.706 | 0.0574 | 0.0263 |
| LoRA MVR | `C_simple` | native (418) | 0.1982 | 0.5691 | 0.0777 | 0.3431 | 0.4761 | 0.133 | 0.7595 | 0.5853 | 0.787 | **0.150** | 0.709 | 0.1770 | 0.0215 |
| LoRA MVR | **`D_bimber`** | native (418) | **0.2493** | 0.6718 | 0.0929 | **0.4029** | **0.6196** | **0.217** | 0.8043 | **0.7000** | 0.787 | 0.400 | **0.717** | 0.2273 | 0.0263 |
| *LoRA MVR* | *`D_bimber`* | *SingleGT (419)* | *0.2411* | *0.6617* | *0.0969* | *0.3988* | *0.6158* | *0.250* | *0.8012* | *0.6964* | *0.800* | *0.400* | *0.715* | *0.2220* | *0.0239* |
| **YOLO11s** (`0.02`) | `A_single` | native (419) | 0.0223 | 0.1430 | 0.0000 | 0.0702 | 0.1623 | 0.176 | 0.4172 | 0.2337 | 1.188 | **0.800** | 0.583 | 0.0907 | 0.0000 |
| YOLO11s | `B_integral` | native (418) | 0.0005 | 0.0031 | 0.0000 | 0.0103 | 0.0000 | 0.000 | 0.0000 | 0.0000 | 0.650 | 2.000 | — | 0.0000 | 0.0000 |
| YOLO11s | `C_simple` | native (418) | 0.0023 | 0.0118 | 0.0002 | 0.0246 | 0.0144 | 0.000 | 0.1364 | 0.0260 | **0.475** | **0.800** | **0.625** | 0.0072 | 0.0000 |
| YOLO11s | **`D_bimber`** | native (418) | **0.0512** | **0.3050** | 0.0000 | **0.1330** | **0.3780** | **0.400** | **0.4180** | **0.3970** | 2.750 | 3.700 | 0.597 | **0.1651** | 0.0000 |
| **DinoUNet 16C.7** | `A_single` | native (419) | 0.0270 | 0.2135 | 0.0000 | 0.0699 | 0.4200 | 0.529 | 0.3359 | 0.3733 | 4.350 | 3.500 | 0.555 | 0.0955 | 0.0000 |
| DinoUNet 16C.7 | **`B_integral`** | native (418) | **0.0503** | **0.3495** | 0.0000 | **0.1060** | **0.5646** | 0.650 | **0.4470** | **0.4989** | **3.650** | 3.800 | **0.568** | 0.1555 | 0.0000 |
| DinoUNet 16C.7 | `C_simple` | native (418) | 0.0389 | 0.3110 | 0.0000 | 0.0861 | 0.5096 | 0.633 | 0.4128 | 0.4561 | 3.788 | **3.200** | 0.559 | **0.1794** | 0.0000 |
| DinoUNet 16C.7 | `D_bimber` | native (418) | 0.0382 | 0.2899 | 0.0000 | 0.0895 | 0.5215 | **0.750** | 0.4152 | 0.4624 | 3.837 | 3.450 | 0.559 | 0.1196 | 0.0000 |

*SingleGT sensitivity check (`C_simple` and `D_bimber` evaluated against native `SARAOS/img` boxes) confirmed all ranking conclusions are invariant to the `1–3 px` parallax residual.*

### 5.2 Paired 6-Scene Deltas & Recovered vs. Lost True Positives (`B_integral` Baseline)

| Model | Fusion Rep | vs. Baseline | Mean `ΔAP` `[min, max]` | Scenes `AP+` (/6) | Mean `ΔAP75` | Mean `ΔRecall` | Scenes `R+` (/6) | Mean `ΔFP/img` | Recovered / Lost / Net TPs (vs. `B_integral`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Frozen MVR** | `C_simple` | `A_single` | `-0.0245 [-0.053, +0.017]` | 1/6 | `-0.0007` | `-0.0423` | 3/6 | `+0.217` | — |
| Frozen MVR | `C_simple` | `B_integral` | `+0.0273 [-0.094, +0.095]` | 4/6 | `+0.0129` | `+0.0416` | 4/6 | `-0.367` | `71 / 35 / +36` |
| Frozen MVR | **`D_bimber`** | `A_single` | `+0.0191 [-0.025, +0.065]` | 4/6 | `+0.0147` | `+0.0352` | 5/6 | `+0.050` | — |
| Frozen MVR | **`D_bimber`** | `B_integral` | **`+0.0710 [-0.058, +0.213]`** | **5/6** | **`+0.0284`** | **`+0.1191`** | **5/6** | **`-0.533`** | **`93 / 32 / +61`** |
| **LoRA MVR** | `C_simple` | `A_single` | `-0.0436 [-0.111, +0.003]` | 1/6 | `-0.0389` | `-0.0492` | 2/6 | `+0.267` | — |
| LoRA MVR | `C_simple` | `B_integral` | `+0.0209 [-0.093, +0.161]` | 3/6 | `+0.0039` | `+0.0526` | 4/6 | `-0.333` | `67 / 32 / +35` |
| LoRA MVR | **`D_bimber`** | `A_single` | `+0.0100 [-0.052, +0.072]` | 4/6 | **`-0.0077`** | `+0.1063` | **6/6** | `+0.183` | — |
| LoRA MVR | **`D_bimber`** | `B_integral` | **`+0.0745 [-0.034, +0.266]`** | 4/6 | **`+0.0351`** | **`+0.2082`** | **5/6** | **`-0.417`** | **`110 / 15 / +95`** |
| **YOLO11s** | `C_simple` | `A_single` | `-0.0202 [-0.062, +0.000]` | 0/6 | `+0.0016` | `-0.1319` | 0/6 | `-0.950` | `6 / 0 / +6` |
| YOLO11s | **`D_bimber`** | `A_single` | `+0.0378 [+0.010, +0.100]` | **6/6** | `+0.0002` | `+0.1998` | **6/6** | `+1.117` | — |
| YOLO11s | **`D_bimber`** | `B_integral` | `+0.0655 [+0.018, +0.170]` | **6/6** | `+0.0002` | `+0.3462` | **6/6** | `+2.233` | **`158 / 0 / +158`** |
| **DinoUNet 16C.7** | `C_simple` | `B_integral` | `-0.0153 [-0.031, +0.013]` | 1/6 | `0.0000` | `-0.0364` | 1/6 | `+0.383` | `24 / 47 / -23` |
| DinoUNet 16C.7 | `D_bimber` | `B_integral` | **`-0.0163 [-0.067, +0.027]`** | 3/6 | `0.0000` | `-0.0178` | 3/6 | `+0.367` | **`44 / 62 / -18`** |

### 5.3 Per-Scene Highlights (`Thermal LoRA Full-MVR`)
- `D_bimber` improved `AP` over `B_integral` most strongly on `TRAIN/O4` (`0.149 → 0.415`, `AP75 0.009 → 0.274`, `R 0.533 → 0.833`), `TRAIN/O2` (`0.153 → 0.270`, `R 0.440 → 0.680`), and `TRAIN/O1` (`0.147 → 0.240`, `R 0.120 → 0.460`), while `VALID/O6` (`0.161 → 0.127`, `AP75 0.031 → 0.007`) and `TRAIN/O5` (`0.377 → 0.345`) slightly dropped in `AP`.
- Against `A_single`, `D_bimber` boosted `LoRA` recall on **all `6/6` scenes** (`+0.04` to `+0.15`), but `A_single` remained higher in `AP75` on `O1` (`0.069` vs `0.045`), `O5` (`0.214` vs `0.156`), and `O6` (`0.045` vs `0.007`).

### 5.4 Bounded Scene-Disjoint Calibration (`<=0.425` & `<=0.30` FP/img)
Using strictly scene-disjoint threshold sweeps — both `official_TRAIN7 → VALID/O6` and 6-fold leave-one-scene-out (`LOSO`, calibrating on 5 positive scenes + 2 empty controls and evaluating on the held-out positive scene) — revealed **strong cross-scene threshold transfer instability**:
- **Best LOSO operating point at `<=0.425` FP/img:** `Thermal LoRA Full-MVR` on **`A_single_thermal`** (`thr=0.65`, mean held-out `Recall 0.2999`, `IoU75 Recall 0.1214`, `FP/img 0.433`, `3/6` folds under budget) outperformed `D_bimber_fusion` (`thr=0.70`, `Recall 0.1974`, `IoU75 Recall 0.0838`, `FP/img 0.450`, `3/6` folds under budget).
- At conservative **`<=0.30` FP/img**, `LoRA + D_bimber` (`thr=0.75`) transferred under budget in `5/6` folds (`mean FP 0.250`) but dropped to `Recall 0.0686`, whereas `LoRA + A_single` (`thr=0.675`) held `Recall 0.2198` (`FP 0.350`, `3/6` folds).
- **`DinoUNetInspired (16C.7)`** hit the upper grid cap (`thr=0.999`) with `0/6` LOSO folds meeting `<=0.425` FP/img across all 4 representations (`mean FP 3.60–4.60`), confirming that its ForestPersonsIR `256×320` foreground probability calibration does not transfer zero-shot to AOS thermal scenes.

### 5.5 Runtime, Fusion Overhead & Peak Memory (Apple M4 MPS)

| Stage / Detector | Latency (`ms/img`) | Peak Device Memory (`MiB`) | Process Max RSS (`MiB`) |
|---|---:|---:|---:|
| FFT PCC Alignment Scan (`3,079` frames) | `9.35` | CPU | — |
| `C_simple_fusion (0.5/0.5)` preprocessing | `0.75` | CPU | — |
| `D_bimber_fusion` (VGG19 + Tikhonov) preprocessing | `72.60` | MPS | — |
| `Thermal Frozen Full-MVR` (`320` imgs) | `223.18` | `2,858.1` | `1,430.7` |
| `Thermal LoRA Full-MVR` (`320` imgs) | `234.77` | `3,018.4` | `1,430.7` |
| `Thermal YOLO11s` (`320` imgs) | `64.32` | `1,123.3` | `944.0` |
| `DinoUNetInspired 16C.7` (`320` imgs: `28.55` fwd + `1.01` post) | `29.56` | `2,214.8` | `1,430.7` |

---

## 6. Remaining Limitations & Recommended Next Step

1. **Dense-foliage occlusion not exercised on `O1–O6`:** `TRAIN/O1–O5` and `VALID/O6` are largely open-canopy winter flights; the occlusion-removal value of `B_integral` and `D_bimber` vs. `A_single` under heavy forest canopy remains untested until locked `TEST` (`F0–F7`) is cleared for a single final evaluation or an independent dense-canopy paired benchmark (e.g., `WiSARD`) is evaluated.
2. **Additive saliency increases background false positives:** Youssef & Bimber's additive saliency boosts thermal clutter alongside people, hurting low-FP FROC and LOSO transfer relative to `A_single` on `LoRA`. Learned or domain-adapted thermal fusion (or feature-level fusion on calibrated multi-modal pairs) would be required before operational deployment.
3. **Thermal-only adaptation:** True 3-channel RGB + Thermal + Integral fusion per Youssef & Bimber (2024) requires spatially registered RGB and thermal streams (target candidate: `MR-03` / `MR-07` `WiSARD` alignment audit).
4. **Next bounded roadmap step:** Proceed only upon explicit authorization to **`MR-03` Stage-W0** (`971.6 MB` single-flight `WiSARD` sample structural + RGB–thermal spatial alignment audit) or external HPC cluster execution (`MR-10` / `MR-09` / `MR-11`) once cluster specs are confirmed.

---

## 7. Exact Reproducibility Commands

```bash
cd "/path/to/forest-drones"
export LOGXY_ROOT="/path/to/LogXY"
export LOGXY_DATA_ROOT="$LOGXY_ROOT/data"
export LOGXY_OUTPUT_ROOT="$LOGXY_ROOT/outputs"
export LOGXY_CHECKPOINT_ROOT="$LOGXY_ROOT/outputs"
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_ROOT/experiment_tracking"

# 1. Run focused MR-08 / MR-17 unit tests
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" -m pytest -q tests/test_aos_fusion_mr08_mr17.py

# 2. Reproduce full MR-08 / MR-17 benchmark with mandatory online W&B tracking
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" \
  scripts/run_mr08_mr17_aos_single_integral_fusion.py \
  --yolo-zip "$LOGXY_DATA_ROOT/aos/downloads/YOLO.zip" \
  --code-dir "$LOGXY_DATA_ROOT/aos/fusion_2024/code" \
  --data-dir "$LOGXY_DATA_ROOT/aos/fusion_2024/data" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr08_mr17_aos_single_integral_fusion" \
  --yolo-python "$LOGXY_ROOT/.venv-yolo/bin/python" \
  --device auto
```

### Local Visualizations Generated (Outside Git)
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/mr08_mr17_representation_comparison.png`
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/thermal_lora_full_mvr_best_fusion_gain.png`
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/thermal_lora_full_mvr_worst_fusion_drop.png`
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/thermal_lora_full_mvr_empty_negative_control.png`
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/dino_unet_pseudo_mask_p16c7_best_fusion_gain.png`
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/dino_unet_pseudo_mask_p16c7_worst_fusion_drop.png`
- `$LOGXY_ROOT/outputs/mr08_mr17_aos_single_integral_fusion/visualizations/dino_unet_pseudo_mask_p16c7_empty_negative_control.png`
