# MR-24 — Historical Search-and-Rescue (SAR) Benchmark Re-evaluation

**Date:** 2026-12-12  
**Roadmap Item:** `MR-24` (Bounded Saved-Prediction SAR Audit following `MR-23`)  
**W&B Online Run:** [`qh93g40r`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/qh93g40r) (`project=logxy`, `group=mr24_historical_sar_reevaluation`, aggregate-only; prior aborted runs `qlai6tml` [AOS path], `03b9m50y` [canceled after catching `16A.15`/`POP val400` manifest mismatches], and `txsce7yh` [RGB `attributes.visibility_level` key] transparently documented)  
**Scope & Integrity Guards:** **Zero retraining and zero new inference.** All **`49 / 49`** non-TEST historical saved-prediction runs reproduced their historical `AP`, `AP50`, `AP75`, `Recall@IoU50`, and `FP/image@IoU50` baselines within tolerance (`reproduction_all_passed: true`) before newly computed `AP25`, `Recall@IoU25`, and `FROC25` results were accepted. Protected `TEST` partitions (`ForestPersonsIR test1376`, `POP protected_test900`, `AIResQ 1988`, `AOS TEST`, `ForestPersons test.json`) were hard-blocked via `assert_mr24_split_allowed` and are cited read-only without recomputation.

> **Methodological Caveat:** Relaxing the matching threshold from `IoU 0.50` to `IoU 0.25` does **not** improve any detector's weights or box quality. It measures how reliably each detector identifies a person's approximate location for aerial Search-and-Rescue (SAR) operations. Standard COCO `AP` (`0.50:0.05:0.95`) is strictly separated from `AP25`, and each IoU threshold uses independent one-to-one greedy matching and FP accounting.

---

## 1. Direct Answers to the Six Research Questions

### Q1. How much does the YOLO–DINOv3 performance gap change at IoU25, IoU50, and IoU75?
- **Canonical RGB `holdout1200` (`1,200` images, `1,461` GT, `10,000` paired 50-folder bootstrap resamples):**
  - **`YOLO11s − Frozen Full-MVR`** collapses by **`93.5%`** from `AP75` to `AP25`:
    - `AP75`: **`+35.06 pp`** (`95% CI [+28.66, +40.91]`, Bonferroni `simCI [+27.17, +42.07]`)
    - `AP50`: **`+8.94 pp`** (`95% CI [+4.51, +13.35]`, `simCI [+3.49, +14.41]`)
    - `AP25`: **`+2.29 pp`** (`95% CI [-0.25, +5.04]`, `simCI [-0.99, +5.68]` — **95% CI includes zero**)
    - `FROC@0.425`: drops from **`+6.84 pp`** (`[+3.23, +10.31]`) at IoU50 to **`+2.26 pp`** (`[-0.82, +5.33]`) at IoU25 (`94.46%` vs `92.20%`, 95% CI includes zero).
  - **`YOLO11s − LoRA Full-MVR`** follows the exact same collapse: `AP75 +35.89 pp` → `AP50 +8.28 pp` → **`AP25 +2.09 pp` (`[-0.62, +4.87]`)**; `FROC@0.425` `+6.78 pp` → **`+2.40 pp` (`[-0.67, +5.57]`)**.
  - **`LoRA Full-MVR − Frozen Full-MVR`** remains statistically indistinguishable from zero at **all** IoUs (`AP25 +0.20 pp [-0.21, +0.62]`, `AP50 +0.66 pp [-0.50, +1.72]`, `AP75 -0.83 pp [-2.92, +0.91]`, `FROC25@0.425 -0.14 pp [-0.71, +0.42]`).
  - **Low-data RGB caveat (`Clean-B400`, `val600`):** On 400 training images, `YOLO11s` retains a large statistically significant lead even at IoU25 (`AP25 +13.22 pp [+9.27, +16.79]`, `FROC25@0.425 +13.73 pp [+8.78, +18.31]`), and on `RGB val600` (`train5000`), YOLO leads `AP25` by `+4.12 pp [+1.86, +6.65]` (Frozen) / `+3.25 pp [+1.04, +5.72]` (LoRA). **Thus, IoU25 does NOT invert the RGB ranking (YOLO11s stays #1), but shrinks the large-data RGB gap by ~75–94% into near-parity.**
- **Thermal `ForestPersonsIR val600` (`600` images, `600` GT, `2,000` paired image resamples; 3-sequence caveat noted):**
  - `YOLO11s (t1000) − Frozen (t1000)`: `AP75 +38.13 pp` → `AP50 +1.67 pp` → **`AP25 +1.47 pp` (`[+0.70, +2.32]`)**, while **`FROC25@0.425` favors Frozen MVR (`100.00%` vs `99.50%`, `-0.50 pp [-1.17, 0.00]`)** at less than half the locked FP rate (`0.223` vs `0.480` FP/image).
- **Cross-Domain Thermal AOS (`MR-18A` Slice A, `432` images, `2,268` GT):** **Complete ranking inversion vs. RGB.** `Thermal YOLO11s` remains collapsed even at IoU25 (`AP25 = 0.0011`, `R25 = 0.44%`), whereas `DinoUNetInspired Pseudo (16C.7)` surges to **`AP25 = 0.8535 / R25 = 94.40%`**, `LoRA` to `0.6748`, and `Frozen` to `0.6016`.

### Q2. Which models detect the most people under the same false-positive budget?
- **RGB (`holdout1200`, `train5000`):** **`YOLO11s`** leads at every matched FP budget (`FROC25@0.15 / 0.25 / 0.30 / 0.35 / 0.425 = 91.44% / 92.88% / 93.29% / 93.98% / 94.46%`), beating `Frozen` (`83.92% / 88.36% / 89.87% / 90.97% / 92.20%`) and `LoRA` (`84.12% / 88.57% / 89.73% / 90.83% / 92.06%`) by `~7.3–7.5 pp` at ultra-tight `0.15 FP/img` and narrowing to `~2.3 pp` at `0.425 FP/img`.
- **Thermal in-domain (`ForestPersonsIR val600`):** **`Thermal Frozen Full-MVR (t1000/t3000)`** (`FROC25@0.425 = 100.00%`, locked `R25 = 99.50%–99.83% @ FP25 = 0.223–0.232`), **`Thermal LoRA (t3000)`** (`99.83%`), and **`DinoUNetInspired Box-Mask (16C.7, t400)`** (`99.83% @ locked FP25 = 0.207`, `24.1 ms/img`) lead at `<= 0.425 FP/img`, ahead of `YOLO11s t1000` (`99.50%`, locked `FP25 = 0.480`) and `DinoUNetInspired Pseudo (16C.7, t400)` (`99.17% @ locked FP25 = 0.270`). At matched `train400`, every DINOv3 model (`99.17%–99.83%`) clearly beats `Thermal YOLO11s t400` (`94.17%`).
- **Thermal cross-domain AOS (`MR-18A` & `MR-18C`):** **`DinoUNetInspired Pseudo-Mask (16C.7)`** leads decisively (`MR-18A R25 = 94.40% / AP25 = 0.8535`; `MR-18C` 6-fold LOSO `FROC25@0.425 = 91.3% / AP25 = 0.9225`).

### Q3. Which model performs best under heavy vegetation (`vis = 20%` and `40%`)?
- **RGB (`holdout1200`):** **`YOLO11s`** retains a decisive **`+10.9 to +13.2 pp`** advantage under heavy vegetation (`vis=20%`: `AP25 = 0.7477`, `R20@IoU25 = 85.34%` vs `LoRA 0.6264 / 74.49%` and `Frozen 0.6088 / 72.14%`). Under moderate occlusion (`vis=40%`), DINOv3 narrows the gap to **`~2 pp`** (`R40@IoU25`: `90.61%` YOLO vs `88.79%` Frozen / `88.48%` LoRA). Notably, **`76%`** of all unique people recovered by DINOv3 at IoU25 (`68/90` Frozen, `68/89` LoRA) belong to the occluded `vis=20/40` strata.
- **Thermal (`ForestPersonsIR val600`):** All top thermal detectors reach **`100.00%`** `R20@IoU25` (`YOLO t1000`, `Frozen t1000/3000`, `LoRA t3000`, `DinoUNet Pseudo 16C.7`, `DinoUNet Box 16C.7`). At matched `train400`, DINOv3 models all hit `100.00%` `R20@IoU25` vs `95.31%` for `YOLO t400`.

### Q4. Are DINOv3 localization errors predominantly missed people or imperfect bounding boxes?
- **Predominantly imperfect bounding boxes and confidence-thresholded candidates — NOT absent person recognition.**
- On **RGB `holdout1200` (`1,461` GT)** at the locked operating threshold (`0.59`):
  - Of `Frozen Full-MVR`'s `238` IoU50 misses, **`90` (`37.8%`)** are already detected at `0.25 ≤ IoU < 0.50` (`+17` more at `0.10–0.25`). Among those `90` approximate boxes, **`53` (`58.9%`) are undersized (`<0.67×` GT area)** and **`36` (`40.0%`) have center displacement (`>0.20` GT diagonal)** — whereas `YOLO11s`'s `40` approximate boxes skew **oversized (`24/40 = 60.0%`)**.
  - Across all saved post-NMS candidates, `Frozen` leaves **only `5 / 1,461` (`0.34%`)** and `LoRA` **only `3 / 1,461` (`0.21%`)** GT people with **no saved `IoU >= 0.25` candidate** (nearly `10×` fewer total misses than `YOLO11s`'s `44 / 1,461` [`3.01%`]!). Nearly every remaining DINOv3 operating-point miss (`143` people) was present in the post-NMS candidates at `IoU >= 0.25` but ranked below `0.59`.
  - Operating-point pure background FPs (`< 0.10 IoU`) are nearly identical across RGB models (`225` YOLO, `238` Frozen, `250` LoRA over `1,200` images, `~0.19–0.21/img`), while DINOv3 suffers **`2.8×` more approximate-localization FPs at IoU50 (`108–111` vs `39`)** that turn directly into true positives at IoU25.
- On **AOS `MR-18A` Slice A (`2,268` GT)**, relaxing IoU50 → IoU25 converts **`+877`** (`DinoUNet`), **`+393`** (`LoRA`), and **`+296`** (`Frozen`) imperfect boxes directly into unique detected people.

### Q5. Does Dino U-Net retain its advantage when prioritizing approximate person localization (`IoU 0.25`)?
- **Split outcome — depends on in-domain vs. cross-domain and mask supervision:**
  - **In-domain `ForestPersonsIR val600` (`IoU 0.25`):** `DinoUNetInspired Pseudo-Mask (16C.6/7)` loses its `+20–25 pp` `AP75` edge at IoU25 (`AP25 = 0.9641 / 0.9764`, `FROC25@0.425 = 0.9900 / 0.9917` vs `Frozen t1000 0.9771 / 1.0000` and `LoRA t3000 0.9809 / 0.9983`), whereas **`DinoUNetInspired Box-Mask (16C.7, t400)`** achieves **`AP25 = 0.9871`, `R25 = 99.83% @ FP25 = 0.207`, `FROC25@0.425 = 99.83%`** at **`24.1 ms/img` (`~10×` faster than Full-MVR)** on `2.5×–7.5×` less training data!
  - **Cross-domain Thermal AOS (`MR-18A` & `MR-18C`):** **YES — decisively.** `DinoUNetInspired Pseudo (16C.7)` outperforms `LoRA` and `Frozen Full-MVR` by **`+17.9 to +25.2 pp AP25`** on `MR-18A` (`0.8535` vs `0.6748 / 0.6016`) and **`+66 pp` LOSO `FROC25@0.425`** on `MR-18C` (`91.3%` vs `25.3% / 24.1%`) at `~25 ms/img`.
  - **Controlled `train400` thermal pilot (`MR-23`):** Standalone `Arm C` (`DinoUNet Pseudo`) still dominated all FCOS and joint arms at IoU25 (`FROC25@0.425 = 0.9950`).

### Q6. Which architectures should be prioritized for subsequent full-dataset CUDA training?
1. **RGB (`MR-09`):** Prioritize **`YOLO11s`** (strongest at all IoUs, best under heavy `vis=20%` vegetation and small targets, `21 ms/img`) and **`Frozen DINOv3 Full-MVR`** (within `~2.3 pp` of YOLO at IoU25 on `train5000` with `99.7%` saved candidate coverage) plus **`DinoUNetInspired` RGB box-mask** (`train_dino_unet.py`) to test whether high-resolution U-Net decoding closes DINOv3's RGB `vis=20%` & small-target gap. **Deprioritize RGB rank-4 q/v LoRA** (`+0.20 pp [-0.21, +0.62]` vs Frozen at IoU25).
2. **Thermal (`MR-10` & `MR-05/06` WiSARD):** Prioritize **`DinoUNetInspired` (both `thermal_pseudo_mask` and `box_mask` with multi-sequence calibration)** (`24 ms/img`, `99.2–99.8% R25`, unmatched cross-domain AOS robustness) alongside **`Thermal Frozen Full-MVR`** (`100% FROC25@0.425`, `0.223 FP/img`) and **`Thermal YOLO11s`** (multi-dataset training needed to cure single-domain AOS fragility).
3. **Deprioritize:** Legacy `Thermal U-Net / nnU-Net FCOS` (`AP25 0.84–0.87`) and single-stage joint `MR-23 Arm D` as a replacement for `Arm C`.

---

## 2. RGB Reference Comparison (`ForestPersons holdout1200` & `val600`)

### 2.1 Canonical RGB `holdout1200` (`1,200` images, `1,461` GT, `50` folders)

| Model (`train5000`) | `ms/img` | `AP` | `AP25` | `AP50` | `AP75` | `R25 / FP25` | `R50 / FP50` | `FROC25 @0.15/0.30/0.425` | `FROC50 @0.30/0.425` | `vis20 AP25 / R25` | `vis40 AP25 / R25` | `Ctr25` / `Area25` | `Rec +ppl` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| **YOLO11s** (`thr=0.04`) | `21` | `0.5710` | **`0.9333`** | `0.9027` | `0.6247` | **`0.9336 / 0.303`** | `0.9062 / 0.337` | **`0.914 / 0.933 / 0.945`** | `0.900 / 0.914` | **`0.7477 / 0.8534`** | **`0.8534 / 0.9061`** | `6.39 px / 0.987` | `+40` |
| **Frozen Full-MVR** (`0.59`) | `250` | `0.3628` | `0.9104` | `0.8133` | `0.2741` | `0.8987 / 0.300` | `0.8371 / 0.375` | `0.839 / 0.899 / 0.922` | `0.819 / 0.845` | `0.6088 / 0.7214` | `0.7801 / 0.8879` | `10.47 px / 0.954` | `+90` |
| **LoRA Full-MVR** (`0.59`) | `250` | `0.3660` | `0.9125` | `0.8199` | `0.2657` | `0.9001 / 0.319` | `0.8392 / 0.393` | `0.841 / 0.897 / 0.921` | `0.819 / 0.846` | `0.6264 / 0.7449` | `0.7824 / 0.8848` | `10.56 px / 0.969` | `+89` |

### 2.2 Paired 50-Folder Bootstrap Gaps on RGB `holdout1200` (`10,000` resamples, seed `20261209`)

| Comparison | `AP25` (pp) | `AP50` (pp) | `AP75` (pp) | `FROC25@0.425` (pp) | `FROC50@0.425` (pp) |
|---|---|---|---|---|---|
| `YOLO11s − Frozen` | `+2.29 [-0.25, +5.04]` | **`+8.94 [+4.51, +13.35]`** | **`+35.06 [+28.66, +40.91]`** | `+2.26 [-0.82, +5.33]` | **`+6.84 [+3.23, +10.31]`** |
| `YOLO11s − LoRA` | `+2.09 [-0.62, +4.87]` | **`+8.28 [+3.70, +13.18]`** | **`+35.89 [+29.52, +42.30]`** | `+2.40 [-0.67, +5.57]` | **`+6.78 [+3.09, +10.45]`** |
| `LoRA − Frozen` | `+0.20 [-0.21, +0.62]` | `+0.66 [-0.50, +1.72]` | `-0.83 [-2.92, +0.91]` | `-0.14 [-0.71, +0.42]` | `+0.07 [-0.91, +0.97]` |

- **Calibration-only `cal200` IoU25 vs. IoU50 operating points (`<= 0.425` FP/img):** Selecting thresholds on `cal200` at IoU25 vs. IoU50 yielded identical thresholds for `YOLO11s` (`0.047 → R25 0.9295 @ FP25 0.277`) and `Frozen` (`0.570 → R25 0.9117 @ FP25 0.367`), and a slightly looser `0.560` vs. `0.565` for `LoRA` (`R25 0.9206 @ FP25 0.426`).

### 2.3 RGB `val600`, Training-Data Scaling (`Phase 13` / `Clean-B400`), & Scene-Disjoint (`Phase 16A.15`)

| Family & Model | `AP` | `AP25` | `AP50` | `AP75` | `R25 / FP25` | `R50 / FP50` | `FROC25@0.425` | `Rec +ppl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val600` **YOLO11s** (`t5000`) | `0.5541` | **`0.9384`** | `0.8934` | `0.5685` | `0.9413 / 0.298` | `0.9027 / 0.347` | `0.9493` | `+29` |
| `val600` **LoRA Full-MVR** (`t5000`) | `0.3652` | `0.9059` | `0.8142` | `0.2722` | `0.9067 / 0.332` | `0.8520 / 0.400` | `0.9280` | `+41` |
| `val600` **Frozen Full-MVR** (`t5000`) | `0.3533` | `0.8971` | `0.8072` | `0.2362` | `0.9027 / 0.350` | `0.8493 / 0.417` | `0.9200` | `+40` |
| `val600` **RT-DETR-L** (`t400`, sys baseline) | `0.4443` | `0.8777` | `0.7855` | `0.4428` | `0.8613 / 0.378` | `0.7947 / 0.462` | `0.8720` | `+50` |
| `Clean-B400` **YOLO11s** (`t400`, controlled) | `0.4171` | **`0.8942`** | `0.7876` | `0.3826` | `0.8800 / 0.328` | `0.7973 / 0.432` | `0.9013` | `+62` |
| `Clean-B400` **Frozen MVR** (`t400`, controlled) | `0.2088` | `0.7620` | `0.6031` | `0.0635` | `0.7067 / 0.285` | `0.6173 / 0.397` | `0.7640` | `+67` |
| `Phase 13` **Frozen b100 → b400 → b1000 → b5000** | `0.084→0.335` | `0.533→0.740→0.835→0.902` | `0.308→0.775` | `0.015→0.217` | `0.432→0.916` | `0.323→0.835` | `0.503→0.920` | `+82..+54` |
| `Phase 13` **LoRA b100** vs **YOLO b100** | `0.139 / 0.288` | `0.7013 / 0.7628` | `0.481 / 0.615` | `0.026 / 0.240` | `0.644 / 0.712` | `0.512 / 0.621` | `0.692 / 0.729` | `+99 / +68` |
| `16A.15 eval200` **Image-Disjoint** vs **Scene-Disjoint** | `0.228 / 0.145` | `0.7244 / 0.6791` | `0.569 / 0.456` | `0.110 / 0.049` | `0.726 / 0.653` | `0.626 / 0.525` | `0.712 / 0.630` | `+22 / +28` |

*(Note: on `Phase 16A.15`, the scene-disjoint AP drop shrinks from `-11.3 pp` at AP50 to **`-4.5 pp`** at AP25, confirming that much of the cross-scene degradation is bounding-box alignment shift rather than total person blindness!)*

---

## 3. Thermal Reference, Adaptation, Dino U-Net, POP SAHI & AOS Benchmarks

### 3.1 `ForestPersonsIR` Thermal `val600` (`600` images, `600` GT, `3` sequences `052/073/077`)

| Model (Training Budget) | `ms/img` | `AP` | `AP25` | `AP50` | `AP75` | `R25 / FP25` | `R50 / FP50` | `FROC25 @0.30/0.425` | `R20@25 / Sm@25` | `Ctr25 / Area25` | `Rec +ppl` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| **Thermal YOLO11s** (`t1000`) | `21` | `0.7798` | **`0.9918`** | `0.9865` | **`0.9435`** | `0.9950 / 0.480` | `0.9933 / 0.482` | `0.995 / 0.995` | `1.000 / 0.988` | `1.01 px / 1.046` | `+1` |
| **Thermal Frozen MVR** (`t1000`) | `279` | `0.5435` | `0.9771` | `0.9698` | `0.5622` | `0.9950 / 0.223` | `0.9933 / 0.225` | **`0.998 / 1.000`** | `1.000 / 0.964` | `2.01 px / 1.123` | `+1` |
| **Thermal Frozen MVR** (`t3000`) | `275` | `0.5567` | `0.9808` | `0.9808` | `0.5461` | **`0.9983 / 0.232`** | `0.9983 / 0.232` | **`0.998 / 1.000`** | `1.000 / 0.988` | `2.21 px / 1.101` | `+0` |
| **Thermal LoRA MVR** (`t3000`) | `275` | `0.5819` | `0.9809` | `0.9809` | `0.6095` | `0.9983 / 0.365` | `0.9983 / 0.365` | `0.998 / 0.998` | `1.000 / 0.988` | `2.01 px / 1.089` | `+0` |
| **DinoUNet Box-Mask (16C.7)** (`t400`) | `24.1` | `0.4866` | `0.9871` | `0.9740` | `0.3971` | **`0.9983 / 0.207`** | `0.9817 / 0.223` | **`0.998 / 0.998`** | `1.000 / 1.000` | `2.30 px / 1.268` | `+10` |
| **DinoUNet Pseudo (16C.7)** (`t400`) | `24.1` | `0.6673` | `0.9764` | `0.9237` | `0.7938` | `0.9917 / 0.270` | `0.9550 / 0.307` | `0.992 / 0.992` | `1.000 / 1.000` | `1.18 px / 0.957` | `+22` |
| **Thermal YOLO11s** (`t400`, matched) | `21` | `0.6986` | `0.9212` | `0.9150` | `0.8352` | `0.9383 / 0.405` | `0.9383 / 0.405` | `0.923 / 0.942` | `0.953 / 0.952` | `1.22 px / 1.046` | `+0` |
| **Thermal Frozen / LoRA** (`t400`) | `275` | `0.464 / 0.489` | `0.918 / 0.932` | `0.905 / 0.918` | `0.424 / 0.468` | `1.000 / 0.518..0.618` | `0.990 / 0.528..0.628` | `0.992..0.998` | `1.000 / 1.000` | `2.5–2.6 px` | `+6` |
| **Zero-Shot RGB Frozen / YOLO** (`0 IR`) | `275 / 21` | `0.264 / 0.659` | `0.8698 / 0.9692` | `0.663 / 0.957` | `0.095 / 0.778` | `0.912@0.217 / 0.982@0.748` | `0.788 / 0.975` | `0.948 / 0.977` | `0.958 / 0.995` | `3.1 / 1.3 px` | `+74 / +4` |
| **Legacy Thermal U-Net / nnU-Net** (`t400`) | — | `0.373 / 0.363` | `0.8690 / 0.8422` | `0.837 / 0.819` | `0.212 / 0.208` | `0.922@1.05 / 0.865@0.50` | `0.895 / 0.852` | `0.822 / 0.860` | — | — | `+16 / +8` |
| *Ref `MR-23 Arm C` (controlled `256×320`)* | *`23.1`* | *`0.6866`* | *`0.9673`* | *`0.9439`* | *`0.8278`* | *`0.9867 / 0.243`* | *`0.9600 / 0.270`* | *`0.990 / 0.995`* | *`0.991 / 0.988`* | *`1.22 px / 0.964`* | *`+16`* |

### 3.2 POP High-Altitude Thermal (`val400` & `dev200` SAHI — `protected_test900` untouched) & AOS (`MR-18A` Slice A & `MR-18C` — `TEST` untouched)

| Family & Run | `AP` | `AP25` | `AP50` | `AP75` | `R25 / FP25` | `R50 / FP50` | `Rec +ppl` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `POP val400` **Zero-Shot Frozen** (`1,195` GT) | `0.0445` | `0.2951` | `0.1421` | `0.0224` | `0.1849 / 0.305` | `0.1397 / 0.440` | `+54` |
| `POP val400` **Adapt100** | `0.2585` | `0.7465` | `0.6401` | `0.1487` | `0.4527 / 0.207` | `0.4293 / 0.278` | `+28` |
| `POP val400` **Mixed 1:1 Replay** | `0.2415` | **`0.7502`** | `0.6248` | `0.1281` | `0.4151 / 0.133` | `0.3916 / 0.203` | `+28` |
| `POP dev200 SAHI` **Frozen Full → Tiled → Full+Tiled** | `0.050→0.159` | `0.324→0.552→0.535` | `0.163→0.414→0.410` | `0.016→0.097` | `0.218→0.417` | `0.162→0.360` | `+30..+33` |
| `POP dev200 SAHI` **Mixed 1:1 Full → Tiled → Full+Tiled** | `0.250→0.279` | `0.723→0.703→0.707` | `0.603→0.598→0.630` | `0.148→0.199` | `0.609→0.554` | `0.563→0.519` | `+19..+26` |
| `AOS MR-18A Slice A` **Thermal Frozen** (`2,268` GT) | `0.0539` | `0.6016` | `0.2085` | `0.0137` | `0.3329 / 0.632` | `0.2024 / 1.317` | `+296` |
| `AOS MR-18A Slice A` **Thermal LoRA** | `0.0710` | `0.6748` | `0.2645` | `0.0147` | `0.4422 / 0.579` | `0.2690 / 1.488` | `+393` |
| `AOS MR-18A Slice A` **Thermal YOLO11s** | `0.0001` | `0.0011` | `0.0007` | `0.0000` | `0.0044 / 5.880` | `0.0044 / 5.880` | `+0` |
| `AOS MR-18A Slice A` **DinoUNet Pseudo (16C.7)** | `0.0525` | **`0.8535`** | `0.2952` | `0.0014` | **`0.9440 / 2.127`** | `0.5573 / 4.157` | **`+877`** |

- **Note on `POP SAHI` at IoU25:** On `Mixed 1:1`, `full_frame` (`AP25 = 0.7226`) already matches `full_plus_tiled_2x2` (`0.7074`) at IoU25 while costing `5×` less (`250 ms` vs `1,280 ms`), proving SAHI's biggest gain on adapted models is high-IoU localization (`AP75 +35%`) and zero-shot tiny-target recovery (`Frozen AP25 0.324 → 0.552`).

---

## 4. Provenance Audit, Missing Predictions & Read-Only Protected TEST Record

### 4.1 Raw-Candidate & Missing-Artifact Transparency
- **Saved prediction stage:** All historical RGB/IR/POP/AOS COCO JSONs are post-NMS (`YOLO conf >= 0.001`; `DINOv3 Full-MVR top-300 post-NMS conf >= ~0.09`; `DinoUNetInspired` post-component unthresholded `min_score = 0.316–0.872`). Pre-NMS raw logits were not persisted on disk; consistent with Phase 16A.17, post-NMS candidate coverage proves that confidence ranking/thresholding — not missing candidates — dominates DINOv3 operating-point misses (`99.7%` saved IoU25 coverage on RGB `holdout1200`).
- **Aggregate-only historical experiments (NOT silently regenerated):**
  - `MR-08 / MR-17 Stage 1` (AOS Single vs. Integral Fusion, 80 pairs): only aggregate IoU50/75 JSON persisted (no per-box predictions saved).
  - `MR-18B` (AOS Visibility Optimization, 40 viewpoints): superseded on the exact same 40 viewpoints by `MR-18C`, which already ran the full SAR IoU25/50/75 suite (`W&B sgaazjj6`).

### 4.2 Protected TEST Partitions (Read-Only Historical Record — ZERO Recomputation)
- **`ForestPersonsIR test1376` (`recomputed: false`):** Historical published results — Thermal YOLO11s `t1000` (`AP 0.6172 / R50 0.996 / FP 0.7253`), Thermal Frozen `t1000` (`AP 0.3678 / R50 0.961 / FP 0.4397`), Thermal LoRA `t3000` (`AP 0.3511 / R50 0.962 / FP 0.4520`).
- **`POP protected_test900` (`recomputed: false`):** Zero-shot Frozen `AP 0.044`, Adapt100 `AP 0.256`, Mixed 1:1 Replay `AP 0.260`.
- **`AIResQ Benchmark 1,988 images` (`recomputed: false`):** Locked source recall on `2,643` GT — YOLO `76/2,643` (`2.88%`), Frozen `20/2,643` (`0.76%`), LoRA `20/2,643` (`0.76%`); all exceeded `0.425 FP/img`.
- **`AOS TEST F0–F7/F9/F11` (`recomputed: false`):** Published Schedl/Kurmi/Bimber YOLOv3-SPP `TEST`-only JSONs evaluated at `IoU=0.25` in the original paper; strictly separated from `MR-18A/B/C` `TRAIN+VALID` benchmarks.

---

## 5. Reproducibility, Artifacts & Tracking

```bash
# 1. Run focused MR-24 unit tests (IoU25 matching, truncation, split guard, exact bootstrap parity)
PYTHONPATH=src python -m pytest tests/test_mr24_sar_audit.py tests/test_sar_evaluation_metrics.py

# 2. Reproduce full MR-24 saved-prediction SAR audit (zero retraining, zero inference)
python scripts/run_mr24_historical_sar_reevaluation.py \
  --artifact-root "$LOGXY_DATA_ROOT/.." \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr24_historical_sar_reevaluation" \
  --workbook-in "$LOGXY_OUTPUT_ROOT/mr23_joint_dino_unet_fcos/LogXY_Benchmark_20261211_mr23.xlsx" \
  --rgb-holdout-resamples 10000 --secondary-resamples 2000 --seed 20261209 \
  --wandb-mode online --wandb-project logxy
```

- **Online W&B Run (aggregate-only):** [`qh93g40r`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/qh93g40r) (`4` structured summary tables + `4` native bar charts; `139.9 s` total wall time).
- **Sanitized Repo Exports:**
  - [`docs/benchmarks/mr24_historical_sar_reevaluation_2026-12-12.json`](../benchmarks/mr24_historical_sar_reevaluation_2026-12-12.json)
  - [`docs/benchmarks/mr24_sar_all_families_2026-12-12.csv`](../benchmarks/mr24_sar_all_families_2026-12-12.csv)
  - [`docs/benchmarks/mr24_paired_bootstrap_gaps_2026-12-12.csv`](../benchmarks/mr24_paired_bootstrap_gaps_2026-12-12.csv)
  - [`docs/benchmarks/mr24_localization_error_decomposition_2026-12-12.csv`](../benchmarks/mr24_localization_error_decomposition_2026-12-12.csv)
  - [`docs/benchmarks/mr24_calibration_iou25_vs_iou50_2026-12-12.csv`](../benchmarks/mr24_calibration_iou25_vs_iou50_2026-12-12.csv)
- **Local Artifacts (outside Git, under `$LOGXY_OUTPUT_ROOT/mr24_historical_sar_reevaluation/`):** `8` programmatic PNG visualizations (`01`–`08`) and **53-sheet** cumulative workbook `LogXY_Benchmark_20261212_mr24.xlsx` (`MR24 SAR_AllFamilies`, `MR24 ErrDecomp_Bootstrap`).
