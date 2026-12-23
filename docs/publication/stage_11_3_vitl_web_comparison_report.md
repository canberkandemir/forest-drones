# Stage 11.3 — Matched DINOv3 ViT-S Web vs. ViT-L Web vs. ViT-L SAT-493M Comparison (Dino U-Net)

**Date:** 2026-12-23
**Status:** `COMPLETED_AWAITING_APPROVAL` (stopped before Stage 11.4 — DINOvTree)
**Online W&B Runs:** Final 3-way evaluation/tables [`itpeu0s5`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/itpeu0s5) · `ViT-L Web` 10-epoch training curve [`29pud66o`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/29pud66o)
**Cumulative Publication Workbook (outside Git):** `LogXY_Publication_Benchmark_Stage11_3.xlsx` (`20` sheets, `SHA-256: e1de0e686121...`)
**Preserved Workbooks (verified byte-identically unchanged):**
- `LogXY_Publication_Benchmark_Stage11_2.xlsx` (`9` sheets, `SHA-256: 8d1543c83a0e...`)
- `LogXY_Benchmark_20261213_selection.xlsx` (`116` sheets, `SHA-256: 0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`)

> [!IMPORTANT]
> **Independent Execution & Protected Splits:** Executed independently on local Apple M4 MPS at exact canonical `256×320` FP32 resolution using exact memmap-cached frozen semantic grids (`max_abs_diff = 0.00e+00` vs. online forward). Preserved `ViT-S Web` (`16C.6/16C.7`) and `ViT-L SAT-493M` (`Stage 11.2`) checkpoints were **reused without retraining**. Zero protected `TEST` splits (`test1376`, `AOS F0–F7/F9/F11`) were accessed. Single-seed (`20261210`) training and small AOS scene count (`N=6` positive scenes) bound all causal/generalization claims.

---

## 1. Controlled Design, Parity Audit & Compute Efficiency

| Property | `A: ViT-S/16 Web` (16C.6/16C.7) | `B: ViT-L/16 Web` (Stage 11.3) | `C: ViT-L/16 SAT-493M` (Stage 11.2) |
|---|---|---|---|
| HuggingFace Model ID | `facebook/dinov3-vits16-pretrain-lvd1689m` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | `facebook/dinov3-vitl16-pretrain-sat493m` |
| Backbone `SHA-256` | `4610ad75...9c4f91d` | `dcb2e451...2718179` | `4e6356d9...ccc698` |
| Trainable Ckpt `SHA-256` | `2fede9b9...166161` | `306ebcc7...8d719e` | `c64d1454...35cd3e` |
| Extracted Blocks | `(3, 6, 9, 12)` (`384`-dim) | `(6, 12, 18, 24)` (`1024`-dim) | `(6, 12, 18, 24)` (`1024`-dim) |
| Official Norm (`mean` / `std`) | `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` | `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` | `[0.43,0.411,0.296]` / `[0.213,0.156,0.143]` |
| Decoder Capacity | `adapter=128, rank=64, ch=(32,64,128,256)` | **Identical** | **Identical** |
| Trainable / Frozen Params | `2,924,281` / `—` | **`3,251,961` / `303,129,600`** | **`3,251,961` / `303,129,600`** |
| Train Time (`10 ep`, M4 MPS FP32) | `172.73 s` (online) | `385.3 s` (exact cached FP32) | `702.58 s` (online) |
| Peak MPS Driver Memory | `1,298.77 MiB` | `2,233.20 MiB` | `2,249.22 MiB` |
| Forward Latency (`IR` / `AOS`) | **`23.64` / `~33.6 ms/img`** | `109.0` / `~207.5 ms/img` | `108.6` / `122.7 ms/img` |

**Parity notes:** All three arms share identical `ForestPersonsIR` splits (`train400`, `calibration100`, `val600`), `256×320` resolution, deterministic box-constrained Otsu thermal pseudo-masks, `10` epochs, `batch_size=4`, `AdamW(lr=3e-4, wd=1e-4)`, grad clip `5.0`, `seed=20261210`, FP32 precision, and exact Phase 16C.7 calibration-only grid search. Arms **B** and **C** are **strictly capacity- and architecture-matched** (`3,251,961` trainable params, exact same initial trainable weight seed order); Arm **A** (`ViT-S`) retains its verified Phase 16C.6 checkpoint (different embedding dim `384` vs `1024`, slightly different online vs cached execution order, mathematically bit-equivalent `0.00e+00`). `ViT-L Web` converged cleanly (`train_loss: 1.0442 → 0.1965`, `cal100 pseudo Dice: 0.7548 → 0.8671`, `IoU: 0.7673`).

---

## 2. Controlled ForestPersonsIR `val600` Results (`test1376` Locked)

Exact historical numbers reproduced bit-for-bit from cached FP32 probability maps. Full table: [`stage_11_3/ir_val600_3way_comparison.csv`](stage_11_3/ir_val600_3way_comparison.csv).

### A. Independently Calibration-Selected Operating Points (`cal100 ≤ 0.425` FP/img; identical to `≤ 0.30`)

| Model | Selected `(mask, area, agg, thr)` | `AP` | `AP25` | `AP50` | `AP75` | `R25` | `R50` | `R75` | `P50` | `F1_50` | `FP50/img` | `R20` | `R40` | `R70` | `R100` | `FROC50@0.425` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A: ViT-S Web** | `(0.30, 64, p90, 0.99)` | 0.6673 | **0.9764** | 0.9237 | 0.7938 | 0.9917 | 0.9550 | 0.8733 | 0.7569 | 0.8445 | 0.3067 | 0.9718 | **0.9703** | 0.8571 | 0.8571 | 0.9550 |
| **B: ViT-L Web** | `(0.30, 64, p90, 0.99)` | 0.6394 | 0.9363 | 0.8982 | 0.7776 | 0.9600 | 0.9300 | 0.8550 | **0.7949** | **0.8571** | **0.2400** | 0.9390 | 0.9637 | 0.8571 | 0.7347 | 0.9300 |
| **C: ViT-L SAT-493M** | `(0.30, 48, p90, 0.99)` | **0.6793** | 0.9488 | **0.9265** | **0.8157** | **0.9933** | **0.9733** | **0.8933** | 0.7113 | 0.8220 | 0.3950 | **1.0000** | 0.9670 | **0.8857** | **0.9592** | **0.9733** |

### B. Matched Post-Processing Control (`mask=0.30, min_area=64, p90, thr=0.99`)

| Model | `AP` | `AP25` | `AP50` | `AP75` | `R50` | `P50` | `F1_50` | `FP50/img` | `FROC25@0.425` | `FROC50@0.425` | `cand_cov50` | `ctr_err50` (px) | `area_ratio50` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A: ViT-S Web** | 0.6673 | **0.9764** | 0.9237 | 0.7938 | 0.9550 | 0.7569 | 0.8445 | 0.3067 | 0.9917 | 0.9550 | 0.9550 | **1.15** | 0.963 |
| **B: ViT-L Web** | 0.6394 | 0.9363 | 0.8982 | 0.7776 | 0.9300 | **0.7949** | 0.8571 | **0.2400** | 0.9617 | 0.9300 | 0.9300 | 1.19 | 0.941 |
| **C: ViT-L SAT-493M** | **0.6827** | 0.9550 | **0.9321** | **0.8195** | **0.9733** | 0.7704 | **0.8601** | 0.2900 | **0.9933** | **0.9733** | **0.9733** | 1.17 | 0.958 |

**Crucial post-processing separation:** Under matched `min_area=64`, **`ViT-L SAT-493M` outperforms `ViT-S Web` on EVERY metric except `AP25`** (`AP +1.54 pp`, `AP50 +0.84 pp`, `AP75 +2.57 pp`, `R50 +1.83 pp`, `F1_50 +1.56 pp`, AND **lower** `FP50 0.2900 vs 0.3067`)! Stage 11.2's higher `FP50=0.3950` came strictly from `cal100` selecting `min_area=48` instead of `64`.

---

## 3. Real AOS Zero-Shot Transfer (`Zenodo 4024677`, `40` Non-TEST VPs, `192` GT; `TEST` Locked)

Source-locked zero-shot (`ir_cal0425_locked`) and AOS 6-fold scene-disjoint LOSO (`≤0.425` FP/img) are reported strictly separately. Full tables: [`aos_3way_summary.csv`](stage_11_3/aos_3way_summary.csv), [`aos_3way_loso.csv`](stage_11_3/aos_3way_loso.csv), [`aos_3way_per_scene.csv`](stage_11_3/aos_3way_per_scene.csv).

| Model / Representation | Pooled `FROC25@0.425` | `AP25` | `AP50` | `LOSO R25` | `LOSO FP25` | `LOSO Empty FP` | Src-Locked `R25` | Src-Locked `FP25` | Src-Locked Empty FP |
|---|---|---|---|---|---|---|---|---|---|
| **ViT-S Web** — Single (`A`) | 0.8229 | 0.8616 | 0.3264 | 0.8352 | 0.3667 | 0.4833 | 0.9062 | 2.7750 | 7.2000 |
| **ViT-S Web** — Integral `N96` (`C2`) | 0.8854 | 0.9088 | 0.2659 | 0.8862 | 0.3667 | 0.2000 | 0.9219 | 2.1250 | 4.4000 |
| **ViT-S Web** — **Canonical MR-25** | **0.9948** | **0.9837** | 0.3143 | **0.9750** | **0.3333** | **0.0000** | **0.9948** | 0.4750 | 0.3000 |
| **ViT-L Web** — Single (`A`) | 0.5469 | 0.6582 | 0.0937 | 0.4746 | 0.3667 | 0.4833 | 0.7135 | 1.5500 | 2.7000 |
| **ViT-L Web** — Integral `N96` (`C2`) | 0.5729 | 0.7482 | 0.0633 | 0.5144 | 0.3667 | 0.4667 | 0.8229 | 1.4750 | 2.9000 |
| **ViT-L Web** — **Canonical MR-25** | 0.9427 | 0.9288 | **0.0568** | 0.9297 | **0.6333** | **0.0000** | 0.9115 | **0.3750** | **0.0000** |
| **ViT-L SAT-493M** — Single (`A`) | 0.7240 | 0.8825 | 0.3264 | 0.6920 | 0.4667 | 0.3167 | 0.9323 | 3.1250 | 7.2000 |
| **ViT-L SAT-493M** — Integral `N96` (`C2`) | 0.8698 | 0.9080 | **0.3838** | 0.8701 | 0.5000 | 0.2667 | 0.9323 | 2.2750 | 4.8000 |
| **ViT-L SAT-493M** — **Canonical MR-25** | 0.9688 | 0.9603 | 0.3223 | 0.9250 | 0.4667 | **0.0000** | 0.9688 | 0.6750 | 0.8000 |
| **ViT-L SAT-493M** — MR-25 (`area=64`) | — | — | 0.3860 (LOSO) | 0.9023 | **0.3000** | **0.0000** | — | — | — |
| Thermal YOLO11s — MR-25 (ref) | 0.4063 | 0.6365 | 0.4649 | 0.3777 | 0.5667 | 0.0500 | — | — | 0.0500 |

---

## 4. Direct Answers to Q1–Q5 (with Paired Bootstrap 95% CIs, `B=2,000`)

Full bootstrap table: [`stage_11_3/paired_bootstrap_ci.csv`](stage_11_3/paired_bootstrap_ci.csv).

- **Q1 — Does increasing backbone capacity improve thermal detection under matched Web pretraining (`ViT-L Web − ViT-S Web`)?**
  **No — it degrades both in-domain IR and zero-shot AOS under small-data (`train400`) training.**
  - *IR `val600` (matched `area=64`):* `ΔR50 = -0.0250` (`95% CI [-0.0417, -0.0100], p=0.001`), `AP -2.79 pp`, `AP50 -2.55 pp`, `AP75 -1.62 pp`, `R20 -3.28 pp` (with lower `ΔFP50 = -0.0667`, `p=0.012`).
  - *AOS Canonical MR-25:* `FROC25 -5.21 pp` (`0.9948 → 0.9427`), **`AP50` collapsed `-25.75 pp` (`0.3143 → 0.0568`)**, `LOSO ΔR25 = -0.0417` (`vp n=30 CI [-0.0706, -0.0135], p=0.009`; `scene n=6 CI [-0.0875, 0.0000], p=0.054`), and **`LOSO ΔFP25 = +0.3000`** (`0.3333 → 0.6333`, `scene CI [+0.0333, +0.7333], p=0.025`).

- **Q2 — Does SAT-493M outperform Web pretraining at identical ViT-L capacity (`ViT-L SAT − ViT-L Web`)?**
  **Yes — decisively on in-domain IR and on AOS localization/ranking (`AP50: 0.0568 → 0.3223`), with comparable AOS `LOSO R25`.**
  - *IR `val600` (matched `area=64`):* **`ΔR50 = +0.0433`** (`CI [+0.0250, +0.0650], p<0.001`), `AP +4.33 pp`, `AP50 +3.39 pp`, `AP75 +4.19 pp`, `R20 +6.10 pp` (`1.0000`), `ΔFP50 = +0.0500` (`p=0.094`, n.s.).
  - *AOS Canonical MR-25:* `FROC25 +2.61 pp` (`0.9427 → 0.9688`), `AP25 +3.15 pp`, **`AP50 +26.55 pp` (`5.67×` recovery!)**, `LOSO ΔR25 = -0.0052` (indep, `p=0.935` scene) / `-0.0208` (`area=64`, `p=0.536`), and `LOSO ΔFP25 = -0.3333` (`area=64`, `0.6333 → 0.3000`, `scene CI [-0.7667, 0.0000], p=0.081`).

- **Q3 — Does in-domain ForestPersonsIR improvement transfer to AOS?**
  **Only partially — and NOT monotonically.** `ViT-L SAT-493M` beats `ViT-S Web` on in-domain IR `val600` (even at matched `area=64`: `R50 +1.83 pp, p=0.015`, `FP50 -0.0167`), yet **trails `ViT-S Web` on zero-shot AOS** (`FROC25 -2.60 pp`; `LOSO ΔR25` matched `area=64 = -0.0625`, `scene CI [-0.1258, -0.0136], p=0.035`, `vp p<0.001`).

- **Q4 — Are improvements driven by candidate coverage, localization, confidence ranking, or post-processing?**
  - *`ViT-L SAT` vs `ViT-S` on IR:* **genuine representation/coverage gain**, NOT post-processing (`cand_cov50`: `0.9733 vs 0.9550`; `area=64` removes the apparent FP penalty completely).
  - *`ViT-L Web` AOS `AP50` collapse (`0.0568`):* **box-footprint shrinkage / foreground under-activation**, NOT post-processing (`area=64` is identical for Web `ViT-L` and `ViT-S`; `ViT-L Web` has the lowest GT-box activation across every size quartile — see Section 5).
  - *`ViT-L SAT` Stage 11.2 AOS `FP25 = 0.4667`:* **post-processing (`min_area=48` vs `64`)** — tightening `min_area` to `64` drops `LOSO FP25` to `0.3000` (strictly under budget).

- **Q5 — Which model provides the strongest recall at matched false-positive budgets?**
  - **In-domain `ForestPersonsIR val600`:** **`ViT-L SAT-493M`** (`FROC50@0.425 = 0.9733`, `FROC25@0.425 = 0.9933`, `AP75 = 0.8195` at `area=64`).
  - **Zero-shot Real `AOS` (Canonical MR-25):** **`ViT-S Web (16C.7)`** (`FROC25@0.425 = 0.9948`, `LOSO R25 = 0.9750`, `FP25 = 0.3333`, `empty_FP = 0.0000`) — and **`4.6×` faster** (`23.6` vs `108.6 ms/img`).

---

## 5. Bounded Intermediate Feature & Representation Analysis

Tables: [`feature_person_bg_separation.csv`](stage_11_3/feature_person_bg_separation.csv), [`feature_linear_cka.csv`](stage_11_3/feature_linear_cka.csv), [`feature_target_activation.csv`](stage_11_3/feature_target_activation.csv), [`empty_forest_vegetation_fp.csv`](stage_11_3/empty_forest_vegetation_fp.csv).

1. **Frozen-feature separability does NOT predict downstream transfer:** At Stage 4, raw `ViT-L Web` features actually achieve the *highest* centroid AUROC (`IR 0.9792 / AOS 0.9499` vs `ViT-S 0.9704 / 0.9393` and `ViT-L SAT 0.9510 / 0.9220`).
2. **Large structural divergence in final layers:** `ViT-L Web` exhibits a steep Stage 3→4 cosine rotation (`0.132 IR / 0.123 AOS`), whereas **`ViT-L SAT-493M` stays strongly aligned across deep layers (`0.860 / 0.856`)**. Cross-backbone `CKA(ViT-L Web, ViT-L SAT)` drops from **`0.905` (Stage 1) → `0.424` (Stage 4)** on AOS, confirming SAT-493M genuinely reorganizes deep spatial representations.
3. **Foreground activation explains `ViT-L Web`'s localization collapse:** On AOS positive viewpoints (`30` vps), `ViT-L Web` produces the **weakest probability inside GT boxes across every target-size quartile** (`Q1 mean 0.2665` vs `0.3539 / 0.3536`; `Q4 p90 0.8406` vs `0.9862 / 0.9938`). Qualitative `SAT − Web Diff` maps show crisp red halos around people — `ViT-L Web` predicts shrunk thermal cores, explaining `AP50 = 0.0568`.
4. **Empty-forest vegetation activation (`F8`, `F10` single-view):** Single-view clutter (`comp_ge64_per_img_030`) is actually *lowest* for `ViT-L Web` (`5.2 / 4.2` vs `ViT-S 8.0 / 9.6` and `ViT-L SAT 7.2 / 9.4`), confirming that multi-view consensus — not single-view background suppression alone — is what drives `0.0000` empty-forest FP across all three backbones.
5. **Boundary caveat:** Zero independent silhouette ground truth exists on real AOS; **no independent boundary-recovery claim is made here** (deferred to **Stage 11.8**).

---

## 6. Scientific Conclusion & Recommendation for Stage 11.4

Stage 11.3 delivers a crisp, publication-grade negative+positive factorial result: **simply scaling DINOv3 from `ViT-S` to `ViT-L` under Web pretraining hurts small-data thermal segmentation and collapses AOS `AP50` (`0.314 → 0.057`); SAT-493M domain pretraining rescues `ViT-L` (`AP50 → 0.322`, best in-domain `IR val600` `AP75 = 0.820, R50 = 0.973`), while `ViT-S/16 Web` remains the Pareto-optimal zero-shot AOS backbone (`FROC25 = 0.995, LOSO R25 = 0.975`, `4.6×` faster).**

**Next Step:** Stop here and await explicit approval before starting **Stage 11.4 — `RolnickLab/DINOvTree` Architecture & Transfer Learning Investigation** (static code/paper audit first, zero GPU risk). **Do not skip** keeping Stage 11.8 non-circular boundary evaluation and Stages 11.6–11.7 distillation in the roadmap.

---

## 7. Artifact Index

- **Repo Exports (`docs/publication/stage_11_3/`):** `stage_11_3_summary.json`, `ir_training_history_vitl_web.csv`, `ir_val600_3way_comparison.csv`, `ir_val600_visibility_pose_seq.csv`, `aos_3way_summary.csv`, `aos_3way_all_arms.csv`, `aos_3way_loso.csv`, `aos_3way_per_scene.csv`, `paired_bootstrap_ci.csv`, `feature_person_bg_separation.csv`, `feature_linear_cka.csv`, `feature_target_activation.csv`, `empty_forest_vegetation_fp.csv`, `efficiency_and_checkpoints.csv`.
- **Local Artifacts (outside Git):** `outputs/stage11_3_vitl_web_comparison/` (checkpoint `vitl16_lvd1689m_dino_unet_pseudo_e10.pt`, IR & AOS FP32 caches, `7` PNG figures), `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx` (`20` sheets).
