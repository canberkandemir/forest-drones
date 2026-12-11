# MR-23 — Joint FCOS Detection and Dino U-Net Segmentation with Thermal Pseudo-Mask Supervision (Controlled Thermal Pilot)

**Date:** 2026-12-11  
**Roadmap Item:** `MR-23` (Priority `6D` / CSV `P5D`, Thermal Pilot Stage 1)  
**W&B Online Run:** [`etloizsy`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/etloizsy) (`project=logxy`, `group=mr23_joint_dino_unet_fcos`, aggregate-only; zero raw images, annotations, datasets, checkpoints, or raw predictions uploaded)  
**Protected Split Guard:** `ForestPersonsIR test1376` **strictly locked and untouched** (`test1376_locked: true`); `val600` never used for hyperparameter or threshold selection; canonical reference checkpoints and architectures untouched.

---

## 1. Executive Summary & Practical Verdict

**Research Question:** On matched `ForestPersonsIR` (`train400 / calibration100 / val600`, `256×320`, frozen DINOv3 ViT-S/16, FP32, 10 epochs, seed `20261211`), does sharing a `DinoUNetInspired` decoder across a **joint FCOS detection head and thermal Otsu pseudo-mask segmentation head** ($L_{\text{total}} = L_{\text{FCOS}} + \lambda_{\text{seg}} L_{\text{segmentation}}$) provide a practical Search-and-Rescue (SAR) advantage over standalone Full-MVR FCOS (**Arm A**), Dino U-Net + FCOS (**Arm B**), and standalone Dino U-Net thermal pseudo-mask segmentation (**Arm C**)?

**Headline Practical Verdict — Split Causal Outcome:**

1. **NO — Joint training (`Arm D`) does NOT beat standalone Dino U-Net thermal pseudo-mask segmentation (`Arm C`) on any primary SAR or localization metric, and suffers negative multi-task gradient interference on the segmentation branch.**
   - Standalone **`Arm C`** (`2,924,281` trainable params, `23.10 ms/img` end-to-end on M4 MPS) was the **only** configuration whose `calibration100`-selected operating point transferred within **both** the `<= 0.30` and `<= 0.425` FP/image budgets on `val600`: **`R25 = 0.9867` (`FP25 = 0.2433`), `R50 = 0.9600` (`FP50 = 0.2700`, `P50 = 0.7805`, `F1 = 0.8610`), `R75 = 0.8850`**, ranked **`AP = 0.6866`, `AP25 = 0.9673`, `AP50 = 0.9439`, `AP75 = 0.8278`, `AR@100 = 0.7653`**, matched-FP **`FROC25@0.425 = 0.9950`**, **`FROC50@0.425 = 0.9683`**, **`R20/R40@IoU50 = 0.9765 / 0.9769`**, **`small_R50 = 0.9762`**, and median center error **`1.22 px`**.
   - Every joint **`Arm D`** configuration (`λ_seg ∈ {0.1, 0.5, 1.0}`, across all 5 inference modes) trailed standalone `Arm C` on matched-FP recall (`FROC25@0.425 <= 0.9717` vs `0.9950`; `FROC50@0.425 <= 0.9383` vs `0.9683`), `AP` (`<= 0.6017` vs `0.6866`), `AP75` (`<= 0.7312` vs `0.8278`), and calibration transfer (`FP50/img = 0.7900–4.3867` vs `0.2700` at the `0.425` calibration cap). Even `Arm D (seg_only)` dropped `-8.5 pts AP`, `-9.7 pts AP75`, `-3.5 pts FROC50@0.425`, and `3.2×` higher locked `FP/img` (`0.8683` vs `0.2700`, `+2 / -16` TPs) compared to `Arm C`.
2. **YES — If a pure single-stage FCOS box detector (`fcos_only`, zero segmentation overhead at inference) is required, auxiliary thermal pseudo-mask supervision (`λ_seg ∈ {0.5, 1.0}`) substantially improves FCOS via training-time shared representation learning alone.**
   - Simply replacing the stride-16 Full-MVR neck (**Arm A**, `FROC50@0.425 = 0.5350`, `AP = 0.1975`) with an unsupervised stride-8 Dino U-Net decoder (**Arm B**, `FROC50@0.425 = 0.5117`, `AP = 0.2056`) slightly degraded `AP25/AP50/FROC` under the 10-epoch `train400` budget.
   - Adding joint Otsu pseudo-mask supervision (`Arm D fcos_only`, `21.11 ms/img`, identical inference cost to Arm B) lifted `fcos_only` by **`+10.1 pts AP`** (`0.2056 → 0.3066`), **`+17.8 pts AP50`** (`0.4921 → 0.6697`), **`+10.0 pts AP75`** (`0.1138 → 0.2135`), **`+14.7 pts FROC50@0.425`** (`0.5117 → 0.6583`), **`+17.2 pts FROC25@0.425`** (`0.5200 → 0.6917`), and **`+16.7 pts small_R50`** (`0.3929 → 0.5595` at `λ=0.1`). Adding inference-time `seg_assisted_box_refine` (`+4.28 ms/img`) further doubled FCOS `AP75` (`0.2058 → 0.4355` at `λ=1.0`, `AP 0.3924`) without increasing false positives (`FP50: 1.4317 → 1.3733`).
3. **Conditional Gate Decision:** Because `Arm D` did **not** surpass standalone `Arm C` on matched-FP recall, localization, or calibrated FP transfer, the MR-23 conditional gate for immediate joint RGB / full-dataset replacement is **NOT met** for this single-stage joint design. Any future CUDA cluster follow-up should test **stop-gradient / two-stage asymmetric training** (preserving `Arm C`'s uncorrupted segmentation decoder) and **larger training budgets (`train1000+`, `20–30 epochs`)** where FCOS reaches full convergence rather than duplicating the 10-epoch `train400` joint design on RGB.

---

## 2. Controlled Architecture, Experimental Setup & Verification

### 2.1 Four-Arm Architecture & Gradient Design
Implemented cleanly in [`src/forestpersons/joint_dino_unet_fcos.py`](../../src/forestpersons/joint_dino_unet_fcos.py) without modifying the canonical `DINOv3MVRFCOSHead` or `DinoUNetInspired` classes:

| Arm | Architecture | FCOS Stride / Tap | Seg Head | Trainable Params | End-to-End MPS Latency | Peak Eval Mem |
|---|---|---|---:|---:|---:|---:|
| **Arm A** | Frozen DINOv3 ViT-S/16 + Full-MVR (`3,6,9,12`) + FCOS | `stride=16` (`256 ch`) | None | `923,622` | `15.60 ms/img` | `1,244.6 MiB` |
| **Arm B** | Frozen DINOv3 + `DinoUNetInspired` decoder + FCOS | `stride=8`, `concat(d8, avg_pool2d(d4, 2))` (`96 ch`) | None | `3,393,534` | `21.16 ms/img` | `1,348.7 MiB` |
| **Arm C** | Frozen DINOv3 + `DinoUNetInspired` decoder + Seg head | None | `d4 → 1×1 conv` (`stride=4` upsampled `4×`) | `2,924,281` | `23.10 ms/img` | `1,301.0 MiB` |
| **Arm D** | Frozen DINOv3 + shared `DinoUNetInspired` decoder + Joint FCOS & Seg | `stride=8`, `concat(d8, avg_pool2d(d4, 2))` (`96 ch`) | `d4 → 1×1 conv` (`stride=4` upsampled `4×`) | `3,402,847` (`+9,313` vs Arm B) | `21.11` (`fcos`) / `23.06` (`seg`) / `25.39 ms/img` (`both`) | `1,429.5 MiB` |

- **Why `concat(d8, avg_pool2d(d4, 2))` (`stride=8`, `96 ch`)?** Tapping both `d8` (`64 ch`, `stride=8`) and pooled `d4` (`32 ch`, `stride=4 → 8`) ensures **both** `L_FCOS` and `L_segmentation` backpropagate non-zero gradients into **every** shared decoder block (`spatial_prior`, `semantic_projections`, `fusions`, `fapm`, `decode16`, `decode8`, `decode4`), explicitly verified by unit tests in [`tests/test_mr23_joint_dino_unet_fcos.py`](../../tests/test_mr23_joint_dino_unet_fcos.py).
- **Exact Frozen-Feature Caching Equivalence:** Pre-extracting frozen DINOv3 `(3, 6, 9, 12)` patch grids for `train400 × 2 (orig+hflip) + cal100 + val600` (`1,500` images, `256×320`) took `23.0 s` in RAM (`~1.5 GB`) and is mathematically identical to online backbone execution (`atol=1e-5`, unit-tested). All reported end-to-end latencies and peak evaluation memories above were benchmarked **live** (including the frozen DINOv3 forward pass) on `cal100` on Apple M4 MPS.
- **Controlled Training Protocol:**
  - Dataset: `ForestPersonsIR` `train400` (`400` images), `calibration100` (`100` images, `191` GT), `val600` (`600` images, `600` GT across sequences `052`, `073`, `077`). Protected `test1376` is enforced unreachable via `assert_mr23_split_allowed`.
  - Optimization: FP32 reference precision, AdamW (`lr=3e-4`, `weight_decay=1e-4`), batch size `4`, `10` epochs (`1,000` optimizer steps), deterministic seed `20261211`, identical horizontal-flip sequence across all 7 arms.
  - Identical shared decoder initialization across Arms B, C, and D (`shared_init_sha256`: `65f536f3b7074c8bd489b7d4d976deede8a49cf9935b61c86fc28ab9b2b6840e`).
  - Supervision: `L_FCOS = FocalLoss + 1.0 * GIoULoss + 1.0 * CenternessBCELoss` (canonical FCOS losses); `L_segmentation = 0.5 * BCEWithLogits + 0.5 * SoftDice` against deterministic box-constrained Otsu thermal pseudo-masks (`train400` mean mask-to-box fill ratio = `0.4089`, identical for Arms C and D).
  - Joint loss sweep: $\lambda_{\text{seg}} \in \{0.0\text{ [diagnostic]}, 0.1, 0.5, 1.0\}$.

### 2.2 Exact Diagnostic Verification & Gradient Balance

| Arm | $\lambda_{\text{seg}}$ | Train Time | Peak Train Mem | Weights SHA-256 (prefix) | Ep 10 Total Loss | Ep 10 FCOS Loss | Ep 10 Seg Loss | Ep 10 $\frac{\|\nabla_{\text{seg}}\|}{\|\nabla_{\text{fcos}}\|}$ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `arm_a_full_mvr_fcos` | `0.0` | `34.23 s` | `1,220.5 MiB` | `37347ccd3ac5` | `1.2552` | `1.2552` | — | — |
| `arm_b_dino_unet_fcos` | `0.0` | `109.21 s` | `1,341.9 MiB` | `2e8dec2c3981` | `1.2815` | `1.2815` | — | — |
| `arm_c_dino_unet_seg` | `1.0` | `111.73 s` | `1,286.9 MiB` | `eebdcbdc6857` | `0.2031` | — | `0.2031` | — |
| `arm_d_joint_lam0.0` | `0.0` | `138.21 s` | `1,351.0 MiB` | `c4369eb52d8d` | `1.2815` | `1.2815` | `1.6383` *(untrained)* | — |
| `arm_d_joint_lam0.1` | `0.1` | `135.75 s` | `1,423.5 MiB` | `86f87ec26a45` | `1.3010` | `1.2700` | `0.3100` | `0.0304` |
| `arm_d_joint_lam0.5` | `0.5` | `130.70 s` | `1,423.5 MiB` | `612d604ed15c` | `1.3900` | `1.2580` | `0.2640` | `0.1218` |
| `arm_d_joint_lam1.0` | `1.0` | `135.56 s` | `1,423.5 MiB` | `e827beac73d0` | `1.5144` | `1.2634` | `0.2510` | `0.2006` |

- **Bit-exact `Arm B` vs `Arm D (λ=0.0)` verification:** `max |w_B - w_D0|` across every shared decoder and FCOS parameter was **`0.00e+00`**, and every `cal100` and `val600` metric matched to 4+ decimal places.
- **Gradient & loss balance:** No ad-hoc loss-scale normalization was needed: raw `L_FCOS` (`~1.26–1.28`) and `L_segmentation` (`~0.25–0.31`) yielded smooth, well-behaved shared-decoder gradient ratios `0.030 → 0.122 → 0.201` across $\lambda_{\text{seg}} \in \{0.1, 0.5, 1.0\}$. Notice that `Arm D`'s final segmentation loss (`0.2510–0.3100`) stayed higher than standalone `Arm C` (`0.2031`), providing an early training-time signal of multi-task interference on the segmentation branch.

---

## 3. Controlled Four-Arm Benchmark & $\lambda_{\text{seg}}$ Ablation (`val600`)

All operating thresholds and post-processing parameters were selected **strictly on `calibration100`** (`cal_FP50 <= 0.425` and conservative `<= 0.30`) and then frozen before evaluating on `val600`. Historical exposure caveat: `calibration100` and `val600` were previously used in Phases 16C.6–16C.7; protected `test1376` remains untouched.

### 3.1 Four-Arm Comparison (Canonical `<= 0.425` Calibration Budget)

*(Standard COCO `AP` is reported strictly separately from `AP25`; each IoU threshold uses independent one-to-one matching and FP accounting.)*

| Arm & Mode | `cal100` (R50 / FP50) | `R25` / `FP25` | `R50` / `FP50` | `P50` / `F1_50` | `R75` | `AP` | `AP25` | `AP50` | `AP75` | `AR@100` | `FROC25 @0.30/0.425` | `FROC50 @0.30/0.425` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm A** (`Full-MVR + FCOS`) | `0.6545 / 0.350` | `0.8550 / 1.888` | `0.7217 / 2.022` | `0.2631 / 0.3856` | `0.2233` | `0.1975` | `0.6819` | `0.5440` | `0.0801` | `0.3453` | `0.5733 / 0.6183` | `0.5017 / 0.5350` |
| **Arm B** (`Dino U-Net + FCOS`) | `0.7644 / 0.400` | `0.7783 / 1.652` | `0.7600 / 1.670` | `0.3128 / 0.4431` | `0.3267` | `0.2056` | `0.5162` | `0.4921` | `0.1138` | `0.4352` | `0.4483 / 0.5200` | `0.4433 / 0.5117` |
| **Arm C** (`Dino U-Net + Otsu Seg`) | `0.9319 / 0.280` | **`0.9867 / 0.243`** | **`0.9600 / 0.270`** | **`0.7805 / 0.8610`** | **`0.8850`** | **`0.6866`** | **`0.9673`** | **`0.9439`** | **`0.8278`** | **`0.7653`** | **`0.9900 / 0.9950`** | **`0.9633 / 0.9683`** |
| **Arm D `λ=0.0`** (`fcos_only`, diag.) | `0.7644 / 0.400` | `0.7783 / 1.652` | `0.7600 / 1.670` | `0.3128 / 0.4431` | `0.3267` | `0.2056` | `0.5162` | `0.4921` | `0.1138` | `0.4352` | `0.4483 / 0.5200` | `0.4433 / 0.5117` |
| **Arm D `λ=0.1`** (`fcos_only`)* | `0.8272 / 0.400` | `0.9217 / 2.557` | `0.8267 / 2.652` | `0.2377 / 0.3692` | `0.2867` | `0.2360` | `0.6699` | `0.6064` | `0.1086` | `0.3875` | `0.5967 / 0.6850` | `0.5683 / 0.6467` |
| **Arm D `λ=0.5`** (`fcos_only`) | `0.8010 / 0.320` | `0.9067 / 1.325` | `0.8233 / 1.408` | `0.3689 / 0.5095` | `0.4033` | `0.2999` | `0.7172` | `0.6487` | `0.2135` | `0.4467` | `0.6000 / 0.6750` | `0.5800 / 0.6267` |
| **Arm D `λ=1.0`** (`fcos_only`) | `0.8063 / 0.330` | `0.9067 / 1.353` | `0.8283 / 1.432` | `0.3665 / 0.5082` | `0.3883` | `0.3066` | `0.7286` | `0.6697` | `0.2058` | `0.4425` | `0.6167 / 0.6917` | `0.6033 / 0.6583` |
| **Arm D `λ=1.0`** (`seg_only`) | `0.9058 / 0.240` | `0.9783 / 0.827` | `0.9367 / 0.868` | `0.5189 / 0.6679` | `0.8233` | `0.6017` | `0.9416` | `0.9059` | `0.7312` | `0.6907` | `0.9700 / 0.9717` | `0.9333 / 0.9333` |

*\*`arm_d_joint_lam0.1` had the highest `calibration100` `fcos_only` recall (`0.8272`) under `<=0.425`, whereas `λ=0.5` and `λ=1.0` generalized far better on `val600` (`AP +0.064/+0.071`, `AP75 ~2×`, and nearly half the transferred `FP/img`).*

### 3.2 Conservative `<= 0.30` FP/image Calibration Budget (`val600`)

| Arm & Mode | `cal100` (R50 / FP50) | `val600` `R25` / `FP25` | `val600` `R50` / `FP50` | `P50` / `F1_50` | `R75` |
|---|---|---:|---:|---:|---:|
| **Arm A** (`fcos_only`) | `0.6178 / 0.290` | `0.7583 / 1.122` | `0.6500 / 1.230` | `0.3457 / 0.4514` | `0.2117` |
| **Arm B** (`fcos_only`) | `0.7225 / 0.230` | `0.7217 / 1.205` | `0.7117 / 1.215` | `0.3694 / 0.4863` | `0.3083` |
| **Arm C** (`seg_only`) | `0.9319 / 0.280` | **`0.9867 / 0.243`** | **`0.9600 / 0.270`** | **`0.7805 / 0.8610`** | **`0.8850`** |
| **Arm D `λ=0.1`** (`fcos_only`) | `0.8168 / 0.260` | `0.8917 / 1.957` | `0.8117 / 2.037` | `0.2850 / 0.4218` | `0.2833` |
| **Arm D `λ=0.5`** (`fcos_only`) | `0.7801 / 0.210` | `0.8883 / 1.053` | `0.8100 / 1.132` | `0.4172 / 0.5507` | `0.3950` |
| **Arm D `λ=1.0`** (`fcos_only`) | `0.7958 / 0.230` | `0.8767 / 1.077` | `0.8083 / 1.145` | `0.4138 / 0.5474` | `0.3867` |
| **Arm D `λ=1.0`** (`seg_only`) | `0.9058 / 0.240` | `0.9783 / 0.827` | `0.9367 / 0.868` | `0.5189 / 0.6679` | `0.8233` |
| **Arm D `λ=0.1`** (`det_level_fusion`) | `0.8639 / 0.180` | `0.9717 / 0.932` | `0.9383 / 0.965` | `0.4930 / 0.6464` | `0.7500` |
| **Arm D `λ=1.0`** (`det_level_fusion`) | `0.9215 / 0.290` | `0.9800 / 1.867` | `0.9500 / 1.897` | `0.3337 / 0.4939` | `0.7717` |

**Key Observation:** Tightening the calibration cap from `0.425` to `0.30` reduced FCOS `val600` false positives by `~20–39%` (`Arm A 2.02→1.23`, `Arm B 1.67→1.22`, `Arm D λ=1.0 fcos_only 1.43→1.15`, `Arm D λ=0.1 det_level_fusion 2.49→0.97`), yet **still** failed to bring any FCOS or joint mode inside `<= 0.425` FP/image on `val600`. Only standalone `Arm C` (`0.2700` FP/image) respected both budgets.

---

## 4. Joint Model Five-Mode Inference Ablation (`Arm D`, `val600`)

Separating **training-time representation gains** (`fcos_only` vs Arm B) from **inference-time head combination** (Modes 2–5) reveals sharply distinct trade-offs (`cal_budget = 0.425` shown below; `0.30` in CSV):

| `Arm D` $\lambda$ | Inference Mode | Locked `R25` / `FP25` | Locked `R50` / `FP50` | `AP` | `AP50` | `AP75` | `FROC50 @0.15/0.25/0.30/0.35/0.425` | `Ctr Err` | `Area50` | `TP50 (+/-)`* |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `λ=0.1` | 1. `fcos_only` | `0.9217 / 2.557` | `0.8267 / 2.652` | `0.2360` | `0.6064` | `0.1086` | `0.427 / 0.547 / 0.568 / 0.602 / 0.647` | `4.31 px` | `0.986` | `+56 / -16` |
| `λ=0.1` | 2. `seg_only` | `0.9767 / 0.750` | `0.9367 / 0.790` | `0.5858` | `0.9131` | `0.7054` | `0.922 / 0.930 / 0.930 / 0.932 / 0.932` | `1.91 px` | `0.944` | `+5 / -19` *(vs C)* |
| `λ=0.1` | 3. `seg_assisted_fcos_conf` | `0.9650 / 2.928` | `0.8483 / 3.045` | `0.2421` | `0.6265` | `0.1101` | `0.447 / 0.557 / 0.597 / 0.640 / 0.685` | `4.31 px` | `0.987` | `+69 / -16` |
| `λ=0.1` | 4. `seg_assisted_box_refine` | `0.9217 / 2.557` | `0.8900 / 2.588` | `0.3118` | `0.6481` | `0.2580` | `0.437 / 0.563 / 0.585 / 0.620 / 0.677` | `3.46 px` | `0.982` | `+79 / -1` |
| `λ=0.1` | 5. `det_level_fusion` | `0.9800 / 2.463` | `0.9500 / 2.493` | `0.5063` | `0.9066` | `0.5496` | `0.907 / 0.917 / 0.917 / 0.917 / 0.917` | `2.88 px` | `0.970` | `+119 / -5` |
| `λ=0.5` | 1. `fcos_only` | `0.9067 / 1.325` | `0.8233 / 1.408` | `0.2999` | `0.6487` | `0.2135` | `0.453 / 0.530 / 0.580 / 0.593 / 0.627` | `3.26 px` | `1.050` | `+58 / -20` |
| `λ=0.5` | 2. `seg_only` | `0.9700 / 1.350` | `0.9333 / 1.387` | `0.5855` | `0.9047` | `0.6914` | `0.925 / 0.930 / 0.932 / 0.932 / 0.932` | `1.41 px` | `0.909` | `+2 / -18` *(vs C)* |
| `λ=0.5` | 3. `seg_assisted_fcos_conf` | `0.9650 / 2.980` | `0.8650 / 3.080` | `0.2368` | `0.5283` | `0.1596` | `0.193 / 0.473 / 0.562 / 0.608 / 0.658` | `3.26 px` | `1.062` | `+79 / -16` |
| `λ=0.5` | 4. `seg_assisted_box_refine` | `0.9083 / 1.323` | `0.8817 / 1.350` | `0.3879` | `0.6956` | `0.3985` | `0.470 / 0.550 / 0.598 / 0.620 / 0.667` | `2.39 px` | `1.012` | `+79 / -6` |
| `λ=0.5` | 5. `det_level_fusion` | `0.9767 / 2.323` | `0.9533 / 2.347` | `0.5649` | `0.9102` | `0.6483` | `0.882 / 0.883 / 0.883 / 0.897 / 0.937` | `1.93 px` | `0.970` | `+119 / -3` |
| `λ=1.0` | 1. `fcos_only` | `0.9067 / 1.353` | `0.8283 / 1.432` | `0.3066` | `0.6697` | `0.2058` | `0.478 / 0.585 / 0.603 / 0.633 / 0.658` | `3.62 px` | `1.010` | `+56 / -15` |
| `λ=1.0` | 2. `seg_only` | `0.9783 / 0.827` | `0.9367 / 0.868` | `0.6017` | `0.9059` | `0.7312` | `0.923 / 0.933 / 0.933 / 0.933 / 0.933` | `1.41 px` | `0.908` | `+2 / -16` *(vs C)* |
| `λ=1.0` | 3. `seg_assisted_fcos_conf` | `0.9650 / 4.290` | `0.8683 / 4.387` | `0.2368` | `0.5201` | `0.1542` | `0.290 / 0.493 / 0.547 / 0.573 / 0.608` | `3.62 px` | `1.016` | `+77 / -12` |
| `λ=1.0` | 4. `seg_assisted_box_refine` | `0.9067 / 1.353` | `0.8867 / 1.373` | `0.3924` | `0.7128` | `0.4355` | `0.480 / 0.592 / 0.613 / 0.650 / 0.687` | `2.68 px` | `0.992` | `+79 / -3` |
| `λ=1.0` | 5. `det_level_fusion` | `0.9833 / 2.520` | `0.9533 / 2.550` | `0.5645` | `0.9042` | `0.6745` | `0.870 / 0.893 / 0.893 / 0.893 / 0.938` | `2.02 px` | `0.952` | `+119 / -3` |
| *Ref* | **Arm C** (`seg_only`) | **`0.9867 / 0.243`** | **`0.9600 / 0.270`** | **`0.6866`** | **`0.9439`** | **`0.8278`** | **`0.943 / 0.957 / 0.963 / 0.965 / 0.968`** | **`1.22 px`** | **`0.964`** | *baseline* |

*\*`TP50 (+/-)` compares FCOS/joint modes against `Arm B` (`fcos_only`), and compares `Arm D (seg_only)` directly against `Arm C` (`seg_only`).*

**Analysis of Inference Modes:**
- **Mode 1 (`fcos_only`):** Pure training-time representation benefit (`+56..58` recovered TPs vs `-15..20` lost vs Arm B; `FROC50@0.425` up `+11.5..14.7 pts`) at zero extra test cost (`21.11 ms/img`).
- **Mode 2 (`seg_only`):** Always outperformed Mode 1 by `+29..35 pts AP` and `+27..30 pts FROC50@0.425`, proving that on a shared decoder, connected-component extraction from the dense probability map still extracts far cleaner boxes than the 10-epoch FCOS head — yet joint training degraded it relative to standalone `Arm C` (`+2 / -16` to `+5 / -19` TPs, `3×–5×` higher `FP/img`).
- **Mode 3 (`seg_assisted_fcos_conf`):** Multiplicative/power score blending (`beta ∈ {0.2, 0.35, 0.5}`) was **destabilizing**: while it nudged `R20@IoU25` up to `0.991–0.995`, it caused severe `cal100 → val600` FP blow-up (`3.05–4.39 FP/img`; `6.08–8.77 FP/img` on `seq 073`) and lowered `AP` and `FROC50@0.425` at `λ=0.5/1.0` because hot background patches boosted false FCOS boxes.
- **Mode 4 (`seg_assisted_box_refine`):** Consistently **beneficial** for FCOS localization without adding FPs: at `λ=1.0`, blending FCOS boxes with overlapping mask components (`alpha=0.35, mask_thr=0.3`) raised `AP` `0.3066 → 0.3924`, more than doubled `AP75` `0.2058 → 0.4355`, cut center error `3.62 → 2.68 px`, and raised locked `R50` `0.8283 → 0.8867` (`+79 / -3` TPs vs Arm B) while trimming `FP50` (`1.432 → 1.373`).
- **Mode 5 (`det_level_fusion`):** Weighted Boxes Fusion (`0.5/0.5`) of FCOS and mask boxes recovered high locked recall (`R50 = 0.9500–0.9533`, `R25 = 0.9767–0.9833`), but inherited FCOS background clutter (`FP50 = 2.35–2.55/img`) and trailed standalone `Arm C` at **every** matched FROC operating point (`0.15` through `0.425` FP/image).

---

## 5. Error Analysis: Visibility Stratification, Visible-Body Occlusion Bias & Per-Sequence Breakdown

### 5.1 Visibility-Stratified Recall & Visible-Body Box-Area Bias (`val600`, `cal_budget = 0.425`)

To test whether thermal Otsu pseudo-mask supervision shrinks predicted boxes onto only the visible hot body fragments of heavily occluded people (`vis=20` and `vis=40`, where GT boxes span the full occluded body), we measured median predicted-to-GT box area ratio (`area_ratio50`) stratified by visibility level alongside visibility-specific recall and small-person recall:

| Arm & Mode | `R20 (IoU50)` | `R40 (IoU50)` | `R70 (IoU50)` | `R100 (IoU50)` | `R20 / R40 (IoU25)` | `Small R25 / R50` | `Area50` (`v20 / v40 / v70 / v100`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A** (`Full-MVR + FCOS`) | `0.6150` | `0.8944` | `0.3429` | `0.3878` | `0.7746 / 0.9538` | `0.4286 / 0.1310` | `1.183` (`1.267 / 1.149 / 1.130 / 1.036`) |
| **Arm B** (`Dino U-Net + FCOS`) | `0.7418` | `0.9142` | `0.3429` | `0.1837` | `0.7746 / 0.9208` | `0.4048 / 0.3929` | `0.900` (`0.968 / 0.875 / 0.897 / 1.345`) |
| **Arm C** (`Dino U-Net + Otsu Seg`) | **`0.9765`** | `0.9769` | `0.8286` | **`0.8776`** | `0.9906 / 0.9934` | `0.9881 / 0.9762` | **`0.964`** (`0.964 / 0.971 / 0.925 / 0.933`) |
| **Arm D `λ=0.1`** (`fcos_only`) | `0.8122` | `0.9571` | `0.5143` | `0.3061` | `0.9437 / 0.9835` | `0.8214 / 0.5595` | `0.986` (`1.111 / 0.927 / 1.054 / 1.466`) |
| **Arm D `λ=1.0`** (`fcos_only`) | `0.8028` | `0.9670` | `0.4286` | `0.3673` | `0.9155 / 0.9802` | `0.7024 / 0.4762` | `1.010` (`1.081 / 0.951 / 1.033 / 1.345`) |
| **Arm D `λ=1.0`** (`seg_only`) | `0.9577` | `0.9670` | `0.8571` | `0.7143` | `0.9812 / 0.9901` | **`1.0000 / 0.9762`** | `0.908` (`0.900 / 0.927 / 0.803 / 0.908`) |
| **Arm D `λ=1.0`** (`box_refine`) | `0.8873` | `0.9802` | `0.6571` | `0.4694` | `0.9155 / 0.9802` | `0.7024 / 0.6667` | `0.992` (`1.050 / 0.948 / 1.284 / 1.200`) |
| **Arm D `λ=1.0`** (`det_level_fusion`) | `0.9624` | **`0.9934`** | `0.8571` | `0.7347` | `0.9812 / 0.9967` | **`1.0000 / 0.9762`** | `0.952` (`0.974 / 0.941 / 0.921 / 1.039`) |

**Key Findings from Error Analysis:**
1. **No catastrophic visible-body shrinkage in `Arm C`:** Standalone `Arm C` preserved GT box area within `3–8%` across all visibility buckets (`v20 = 0.964`, `v40 = 0.971`, `v70 = 0.925`, `v100 = 0.933`) while maintaining `97.65%` `R20@IoU50` and `97.69%` `R40@IoU50`. In thermal UAV imagery, warm body silhouettes span most of the GT box extents even under partial foliage occlusion, and box-constrained Otsu masks (`fill = 0.4089`) teach tight, well-centered boundaries (`1.22 px` center error).
2. **Mild downward area bias under joint interference (`Arm D seg_only`):** At `λ=0.5/1.0`, `Arm D seg_only` tightened to `area_ratio50 = 0.908–0.909` (`v20 = 0.900`, `v70 = 0.803–0.844`), consistent with slightly fragmented masks when shared decoder capacity is split with FCOS.
3. **Why FCOS collapsed on `vis=70/100` and small targets under `train400 × 10 epochs`:** On `val600`, `vis=70` (`35` GTs) and `vis=100` (`49` GTs) are concentrated in smaller/distant targets in `seq 073`. Sparse FCOS center assignment provides far fewer positive spatial samples per image than dense `256×320` pixelwise Otsu supervision, explaining why 10-epoch `train400` `Arm A` achieved only `small_R50 = 0.1310` and `R100 = 0.3878` (whereas the historical `train1000` full-schedule Frozen Full-MVR checkpoint reached `R50 = 0.9933 @ FP50 = 0.225`). Joint supervision (`Arm D fcos_only`) partially rescued small-target FCOS recall (`0.3929 → 0.5595` at `λ=0.1`; `0.6667–0.7738` with `box_refine`), but still lagged dense `Arm C` (`0.9762`).

### 5.2 Per-Sequence Breakdown (`val600`, `cal_budget = 0.425`)

| Arm & Mode | `052` (`R25/R50`, `FP50`) | `073` (`R25/R50`, `FP50`) | `077` (`R25/R50`, `FP50`) |
|---|---|---|---|
| **Arm A** (`Full-MVR + FCOS`) | `0.835 / 0.585` (`1.485`) | `0.825 / 0.695` (`1.205`) | `0.905 / 0.885` (`3.375`) |
| **Arm B** (`Dino U-Net + FCOS`) | `0.770 / 0.760` (`1.555`) | `0.625 / 0.585` (`1.600`) | `0.940 / 0.935` (`1.855`) |
| **Arm C** (`Dino U-Net + Otsu Seg`) | **`0.990 / 0.980` (`0.670`)** | **`0.970 / 0.900` (`0.140`)** | **`1.000 / 1.000` (`0.000`)** |
| **Arm D `λ=0.1`** (`fcos_only`) | `0.965 / 0.875` (`1.650`) | `0.810 / 0.640` (`4.435`) | `0.990 / 0.965` (`1.870`) |
| **Arm D `λ=1.0`** (`fcos_only`) | `0.945 / 0.875` (`1.140`) | `0.785 / 0.630` (`2.290`) | `0.990 / 0.980` (`0.865`) |
| **Arm D `λ=1.0`** (`seg_only`) | `0.990 / 0.990` (`1.595`) | `0.945 / 0.820` (`0.920`) | `1.000 / 1.000` (`0.090`) |
| **Arm D `λ=1.0`** (`seg_assisted_fcos_conf`) | `0.995 / 0.905` (`1.350`) | `0.900 / 0.710` (`8.770`) | `1.000 / 0.990` (`3.040`) |
| **Arm D `λ=1.0`** (`box_refine`) | `0.945 / 0.940` (`1.075`) | `0.785 / 0.735` (`2.185`) | `0.990 / 0.985` (`0.860`) |
| **Arm D `λ=1.0`** (`det_level_fusion`) | `0.995 / 0.995` (`2.945`) | `0.955 / 0.865` (`3.480`) | `1.000 / 1.000` (`1.225`) |

- `seq 073` is the main bottleneck for every FCOS and joint configuration (`FP50` up to `4.435` for `fcos_only` and `8.770` for `seg_assisted_fcos_conf`), whereas `Arm C` achieves `R50 = 0.900` at only `0.140 FP/img` on `073` and a perfect `1.000 / 0.000` on `077`. Note that `Arm C`'s residual `0.670 FP/img` on `seq 052` reproduces the exact sequence-specific FP concentration documented in Phase 16C.7 (`0.695 FP/img`), reinforcing the need for multi-sequence calibration (`MR-10`) before any locked `test1376` evaluation.

---

## 6. Positive & Negative Findings

### Positive Findings
1. **Auxiliary dense thermal pseudo-mask supervision dramatically helps FCOS (`Arm D fcos_only` vs `Arm A/B`):** At zero inference overhead (`21.11 ms/img`), $\lambda_{\text{seg}} = 1.0$ raised `fcos_only` `AP` `+10.1 pts`, `AP50` `+17.8 pts`, `AP75` `+9.2 pts`, `FROC50@0.425` `+14.7 pts`, and `FROC25@0.425` `+17.2 pts` over matched `Arm B`.
2. **Segmentation-assisted box refinement cleanly doubles FCOS `AP75` without extra FPs:** Mode 4 (`alpha=0.35`) lifted `λ=1.0` `AP75` `0.2058 → 0.4355` and `AP` `0.3066 → 0.3924` while slightly lowering `FP50` (`1.432 → 1.373`).
3. **Standalone `Arm C` reproducibility & calibration transfer confirmed:** Re-trained from scratch with a fresh seed (`20261211`) and new grid calibration (`mask_thr=0.7, min_area=32, mean, conf_thr=0.96`), `Arm C` replicated Phase 16C.6/16C.7's breakthrough (`AP 0.6866`, `AP75 0.8278`, `R50 0.9600 @ FP50 0.2700`, `R25 0.9867 @ FP25 0.2433`, `1.22 px` center error, zero visible-body box collapse).
4. **Clean-room engineering verified:** Bit-exact `Arm B == Arm D (λ=0.0)` (`0.00e+00` weight diff), full gradient flow into all 7 shared decoder modules, fast local execution (`~29 min` total for all 7 arms + calibration + SAR eval + plots + W&B on Apple M4 MPS within `1.43 GiB` peak memory).

### Negative Findings & Limitations
1. **Negative multi-task interference on the segmentation head:** Sharing the decoder with FCOS degraded `seg_only` across every $\lambda_{\text{seg}}$ (`AP 0.6866 → 0.5855–0.6017`, `AP75 0.8278 → 0.6914–0.7312`, `FROC50@0.425 0.9683 → 0.9317–0.9333`, `FP50 0.270 → 0.790–1.387`).
2. **Joint detection-level fusion and confidence re-weighting failed to beat standalone `Arm C`:** Mode 3 (`seg_assisted_fcos_conf`) caused catastrophic `cal100 → val600` FP inflation (`3.05–4.39 FP/img`), and Mode 5 (`det_level_fusion`) trailed `Arm C` at every matched FROC point (`0.15–0.425 FP/img`) while inflating locked `FP50` `8.7×–9.4×` (`2.35–2.55` vs `0.27`).
3. **Data/epoch regime caveat:** `train400 × 10 epochs` is a data-efficient pilot regime in which sparse FCOS under-trains relative to pixel-dense Otsu supervision (compare historical `train1000` Frozen Full-MVR FCOS `R50 = 0.9933 @ FP50 = 0.225`). Conclusions apply strictly to this matched controlled regime and should not be conflated with full-dataset convergence.
4. **Historical split exposure & locked test:** `cal100` and `val600` were previously exposed in Phases 16C.6–16C.7; `test1376` remains locked until multi-sequence full-dataset calibration (`MR-10`).

---

## 7. Computational Requirements, Artifacts & Reproducibility

### 7.1 Hardware & Runtime
- **Executed on:** Apple MacBook Pro M4 (`16 GB` unified memory, PyTorch `2.9` MPS, FP32).
- **Total wall time:** `29 min 0 s` sequential (`23.0 s` frozen DINOv3 feature caching + `~13.3 min` training all 7 arms + calibration grid + 38 SAR evaluations + 6 plots + 51-sheet workbook + online W&B sync).
- **Peak memory:** `1,423.5 MiB` (training) / `1,429.5 MiB` (live end-to-end joint inference).
- **External CUDA cluster readiness:** Single `12–16 GB` GPU reproduces the full 7-arm thermal pilot in `<10 min`. Any conditional follow-up (e.g., stop-gradient/two-stage decoder preservation or `train1000+` 30-epoch budget) can run via the same portable CLI with `--device cuda`.

### 7.2 Exact Reproducibility Commands
```bash
# 1. Run focused MR-23 + SAR unit tests
pytest tests/test_mr23_joint_dino_unet_fcos.py tests/test_sar_evaluation_metrics.py

# 2. Reproduce complete MR-23 controlled 4-arm thermal pilot (portable env vars)
python scripts/run_mr23_joint_dino_unet_fcos.py \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons_ir" \
  --backbone-dir "$LOGXY_CHECKPOINT_ROOT/dinov3_vits16" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr23_joint_dino_unet_fcos" \
  --workbook-in "$LOGXY_OUTPUT_ROOT/mr18c_aos_pose_correction/LogXY_Benchmark_20261211_mr18c.xlsx" \
  --device auto \
  --epochs 10 --batch-size 4 --lr 3e-4 --seed 20261211 \
  --wandb-project logxy
```

### 7.3 Saved Outputs & Tracking References
- **Online W&B Run:** [`etloizsy`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/etloizsy) (`4` structured summary tables + `4` native comparison charts; aggregate-only).
- **Sanitized Repo Benchmarks:**
  - [`docs/benchmarks/mr23_joint_dino_unet_fcos_2026-12-11.json`](../benchmarks/mr23_joint_dino_unet_fcos_2026-12-11.json)
  - [`docs/benchmarks/mr23_four_arm_and_joint_modes_2026-12-11.csv`](../benchmarks/mr23_four_arm_and_joint_modes_2026-12-11.csv)
  - [`docs/benchmarks/mr23_per_sequence_val600_2026-12-11.csv`](../benchmarks/mr23_per_sequence_val600_2026-12-11.csv)
  - [`docs/benchmarks/mr23_training_history_2026-12-11.csv`](../benchmarks/mr23_training_history_2026-12-11.csv)
- **Local Artifacts (outside Git, under `$LOGXY_OUTPUT_ROOT/mr23_joint_dino_unet_fcos/`):**
  - `checkpoints/`: 7 resumable `.pt` checkpoints (`arm_a` through `arm_d_joint_lam1.0`).
  - `visualizations/`: 6 programmatic figures (`01_training_curves_fcos_vs_seg.png` through `06_qualitative_boxes_masks_success_failure.png`).
  - `LogXY_Benchmark_20261211_mr23.xlsx`: **51-sheet** cumulative workbook adding `MR23 4Arm_Lambda_SAR` and `MR23 JointModes_Vis_Seq`.
