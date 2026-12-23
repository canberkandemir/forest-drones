# Stage 11.2 — DINOv3 ViT-L/16 SAT-493M + Dino U-Net for Thermal and AOS Person Detection

**Date:** 2026-12-23
**Status:** `COMPLETED_AWAITING_APPROVAL` (stopped before Stage 11.3)
**Online W&B Run (final export/eval):** [`2gws6vns`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2gws6vns) (full 10-epoch curve also preserved in [`wml6yio0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/wml6yio0))
**Separate Publication Benchmark Workbook (outside Git):** `LogXY_Publication_Benchmark_Stage11_2.xlsx` (`9` sheets, `SHA-256: 8d1543c83a0e...`)
**Preserved Internship Workbook (unchanged):** `LogXY_Benchmark_20261213_selection.xlsx` (`116` sheets, `SHA-256: 0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`)

> [!IMPORTANT]
> **Independent Execution & Scale-Confound Disclosure:** This experiment was executed independently on local Apple M4 MPS hardware at exact canonical `256×320` FP32 resolution (zero compromise, zero dependency on external supervisor code or GPUs). **Comparisons between `ViT-L/16 SAT-493M` (`303.1M` frozen backbone, SAT normalization) and historical `ViT-S/16 Web LVD-1689M` (`~21.6M` frozen backbone, ImageNet normalization) are strictly confounded by `~14×` backbone capacity and normalization differences until Stage 11.3 (`ViT-L/16 Web LVD-1689M` control) is executed.**

---

## 1. Architecture, Verification & Efficiency

| Property | `ViT-L/16 SAT-493M` (Stage 11.2) | `ViT-S/16 Web` (16C.7 Reference) |
|---|---|---|
| HuggingFace Model ID | `facebook/dinov3-vitl16-pretrain-sat493m` | `facebook/dinov3-vits16-pretrain-lvd1689m` |
| Safetensors `SHA-256` | `4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698` | Preserved HF cache |
| Trainable Checkpoint `SHA-256` | `c64d14543bc3157b94c6ab572901ab7e433d4c4a676d531e536eda437035cd3e` | `2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161` |
| Extracted Transformer Blocks | `(6, 12, 18, 24)` (`1024`-dim) | `(3, 6, 9, 12)` (`384`-dim) |
| Token Layout (`256×320`) | `325 = 1 CLS + 4 reg + 320 spatial` | `325 = 1 CLS + 4 reg + 320 spatial` |
| Official Normalization (`mean` / `std`) | `[0.43, 0.411, 0.296]` / `[0.213, 0.156, 0.143]` | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Decoder Capacity (`adapter_dim`, `fapm_rank`, `channels`) | `128`, `64`, `(32, 64, 128, 256)` | `128`, `64`, `(32, 64, 128, 256)` |
| Total / Frozen / Trainable Params | `306,381,561` / `303,129,600` / `3,251,961` | `—` / `—` / `2,924,281` |
| Trainable Adapter Delta vs. ViT-S | **`+327,680`** (only `4` `1×1` projections `1024→128`) | `0` |
| Online vs. Cached Semantic-Grid Max Abs Diff | `0.00e+00` (exact FP32 equivalence) | `—` |
| Training Time (`10` ep, `train400`, M4 MPS FP32) | `702.58 s` (`11.7 min`) | `172.73 s` (`2.9 min`) |
| Peak Training / Eval MPS Driver Memory | `2,249.22 MiB` / `2,249.22 MiB` | `1,298.77 MiB` / `1,208.17 MiB` |
| Forward Latency (`IR val600` / `AOS 512→256×320`) | `108.6 ms/img` / `122.73 ms/img` | `23.64 ms/img` / `—` |

Training converged smoothly across all 10 epochs (`loss: 1.0198 → 0.2039`, `bce: 0.0165`, `dice_loss: 0.1874`, `cal100 pseudo loss: 0.9776 → 0.1934`, `cal100 Dice: 0.7547 → 0.8632`, `cal100 IoU: 0.7617`) with zero non-finite gradients and identical pseudo-mask supervision, optimizer (`AdamW lr=3e-4, wd=1e-4`), clip (`5.0`), batch size (`4`), and seed (`20261210`) as Phase 16C.6. Full per-epoch history: [`stage_11_2/ir_training_history.csv`](stage_11_2/ir_training_history.csv).

---

## 2. Controlled ForestPersonsIR `val600` Results (`test1376` Locked)

Exact Phase 16C.7 calibration-only grid search on `calibration100` (`seq 056`) locked:
- **Both `≤0.425` and `≤0.30` FP/image budgets:** `mask_thr = 0.30`, `min_area = 48`, `score_agg = "p90"`, `score_thr = 0.99` (`cal R50 = 0.9424`, `cal FP50 = 0.1800`).
- **Phase 16C.6-style matched (`min_area=8, mean`):** `mask_thr = 0.30`, `score_thr = 0.85` (`cal R50 = 0.9424`, `cal FP50 = 0.3000`).

| Model / Selection | `AP` | `AP25` | `AP50` | `AP75` | `AR100` | `R50` | `P50` | `F1_50` | `FP50/img` | `R20` | `R40` | `R70` | `R100` | `FROC50@0.425` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **ViT-L SAT-493M** (`cal_hpo_0.425` / `0.30`) | **0.6793** | **0.9488** | **0.9265** | **0.8157** | **0.7748** | **0.9733** | 0.7113 | 0.8220 | 0.3950 | **1.0000** | 0.9670 | **0.8857** | **0.9592** | **0.9733** |
| **ViT-L SAT-493M** (`16c6_style`, `min_area=8`) | 0.6795 | 0.9266 | 0.9085 | 0.8133 | 0.7748 | 0.9450 | 0.5857 | 0.7232 | 0.6683 | 0.9671 | 0.9637 | 0.8286 | 0.8163 | 0.9333 |
| ViT-S Web (`16C.7 cal_hpo_0.425` / `0.30`) | 0.6673 | — | 0.9237 | 0.7938 | 0.7585 | 0.9550 | **0.7569** | **0.8445** | **0.3067** | 0.9718 | **0.9703** | 0.8571 | 0.8571 | 0.9550 |
| ViT-S Web Box (`16C.7 cal_hpo_0.425`) | 0.4866 | — | 0.9740 | 0.3971 | 0.5643 | 0.9817 | 0.8147 | 0.8904 | 0.2233 | 0.9812 | 0.9934 | 0.9429 | 0.9388 | 0.9817 |

**Key in-domain IR observations (`vitl_sat_cal_0425` vs. `vits_16c7_pseudo_0425`):**
- Higher ranking & localization: `AP +0.0120`, `AP50 +0.0028`, **`AP75 +0.0219`**, `AR100 +0.0163`, `FROC50@0.425 +0.0183`.
- Higher recall within the `≤0.425` FP/image budget: **`R50 = 0.9733` (`584/600`, `+11` recovered people vs. `573/600`)**, **`R20 = 1.0000` (`213/213`!)**, **`R100 = 0.9592` (`+10.2 pp`)**, `R25 = 0.9933`, `FROC25@0.425 = 0.9933`, median center error `1.17 px`, predicted-to-GT area ratio `0.958`.
- Trade-off: slightly higher transferred FP rate (`0.3950` vs. `0.3067` FP/image, still strictly `≤0.425`, lower `P50 0.7113 vs 0.7569`). Note historical caveat: `calibration100` (`seq 056`) and `val600` (`seqs 052/073/077`) were previously inspected in Phase 16C.6; `seq 052` accounts for `1.015` FP/image while `seq 077` achieves `R50=1.000 / FP=0.000` ([`ir_val600_visibility_pose.csv`](stage_11_2/ir_val600_visibility_pose.csv)). Pose breakdown: `lying R50 = 0.9957 (231 GT)`, `standing R50 = 0.9593 (369 GT)`.

---

## 3. Real AOS Zero-Shot Transfer (`Zenodo 4024677`, `40` Non-TEST Viewpoints; `TEST` Locked)

Evaluated on `O1–O6` (`192` confirmed person GTs) + empty forests `F8/F10` (`1,594` unique source frames + `160` MR-18C reconstructed frames cached in FP32 for Stage 11.8 reuse). **Source-locked zero-shot** (`ir_cal0425_locked`: `mask=0.30, area=48, agg=p90, thr=0.99`) and **AOS 6-fold scene-disjoint LOSO (`≤0.425` FP/img)** are reported strictly separately.

| Model / Representation | Src-Locked `R25` | Src-Locked `FP25` | Src-Locked Empty FP | Pooled `FROC25@0.425` | `AP25` | `AP50` | `LOSO R25` | `LOSO FP25` | `LOSO Empty FP` |
|---|---|---|---|---|---|---|---|---|---|
| ViT-L SAT — Single View (`A`) | 0.9323 | 3.1250 | 7.2000 | 0.7240 | 0.8825 | 0.3264 | 0.6920 | 0.4667 | 0.3167 |
| ViT-L SAT — Integral Uncorr N32 (`B`) | 0.9375 | 2.3250 | 5.3000 | 0.8854 | 0.9054 | 0.3522 | 0.8701 | 0.5000 | 0.2667 |
| ViT-L SAT — Integral PoseCorr N96 (`C2`) | 0.9323 | 2.2750 | 4.8000 | 0.8698 | 0.9080 | **0.3838** | 0.8701 | 0.5000 | 0.2667 |
| **ViT-L SAT — Canonical MR-25 (`N16, R5.5`)** | 0.9688 | 0.6750 | 0.8000 | 0.9688 | 0.9603 | 0.3223 | 0.9250 | 0.4667 | **0.0000** |
| **ViT-L SAT — MR-25** (`area=64` matched diag) | — | — | — | — | — | 0.3860 (LOSO) | 0.9023 | **0.3000** | **0.0000** |
| **ViT-S Pseudo (16C.7) — Canonical MR-25** | — | — | — | **0.9948** | **0.9837** | 0.3143 | **0.9750** | 0.3333 | **0.0000** |
| ViT-S Pseudo (16C.7) — Single View | — | — | 0.4833 | 0.8229 | 0.8616 | 0.3264 | 0.8352 | 0.3667 | 0.4833 |
| Thermal YOLO11s — Canonical MR-25 | — | — | 0.0500 | 0.4063 | 0.6365 | 0.4649 | 0.3777 | 0.5667 | 0.0500 |
| Frozen Full-MVR FCOS — Canonical MR-25 | — | — | 0.0000 | 0.1979 | 0.6132 | 0.2348 | 0.1339 | 0.5667 | 0.0000 |
| LoRA Full-MVR FCOS — Canonical MR-25 | — | — | 0.0000 | 0.0885 | 0.6374 | 0.2753 | 0.1049 | 0.5333 | 0.0000 |
| ViT-S Box (16C.7) — Canonical MR-25 | — | — | 0.1833 | 0.1719 | 0.4907 | 0.1974 | 0.1734 | 0.5000 | 0.1833 |

**Critical cross-dataset AOS findings:**
1. **Canonical MR-25 geometric consensus remains essential for ViT-L SAT-493M too:** it lifts `FROC25@0.425` from `0.7240` (single) → `0.8698–0.8854` (integral) → **`0.9688`**, lifts `LOSO R25` `0.6920 → 0.9250`, and collapses empty-forest FP from `7.20` (`F8` & `F10` single-view) to **`0.0000` (`LOSO`, `F8=0.0, F10=1.6` at source-locked `0.99`)**.
2. **ViT-S Web still leads zero-shot AOS transfer:** `ViT-L SAT-493M` trails `ViT-S Web (16C.7)` by **`-0.0260` `FROC25@0.425`** (`0.9688` vs. `0.9948`) and **`-0.0500` `LOSO R25`** (`0.9250` vs. `0.9750`) at `ir_cal0425_locked` (`min_area=48`), with `LOSO FP25 = 0.4667` (**exceeds `0.425` budget**).
3. **Diagnostic post-processing control (`min_area=64`, matching ViT-S 16C.7):** tightening `min_area` from `48 → 64` reduces `ViT-L SAT-493M` `LOSO FP25` from `0.4667 → 0.3000` (strictly under budget, `DetFusion_DG: 0.2667`, `empty_FP = 0.0000`) while lowering `LOSO R25` to `0.9023` (`-0.0727` vs. ViT-S `0.9750`). Thus the AOS recall gap is **not** merely a `min_area=48 vs 64` artifact — the `ViT-L SAT-493M` checkpoint transfers slightly less robustly to AOS thermal viewpoints despite stronger in-domain `IR val600` scores (and `O2` still shows `0.90` R25 vs `1.00` on `O1/O3/O4/O6`; [`aos_per_scene.csv`](stage_11_2/aos_per_scene.csv)).
4. **No unsupported claims:** AOS has **no** ForestPersonsIR visibility annotations, so no AOS visibility-level claim is made; boundary recovery is **not** claimed from qualitative probability maps and remains deferred to **Stage 11.8** non-circular evaluation.

---

## 4. Recommendation for Stage 11.3

**Proceed directly to Stage 11.3 — Matched `DINOv3 ViT-L/16 Web LVD-1689M` Control** (config already prepared at `configs/publication/stage_11_3_vitl_web_dino_unet.json`, **not executed** in Stage 11.2):

- Stage 11.2 revealed a crisp **in-domain vs. cross-dataset split**: `ViT-L SAT-493M` improved **in-domain `IR val600`** (`AP75 +2.19 pp`, `R50 +1.83 pp`, `R20 = 100%`) at `4.6×` higher latency (`108.6` vs. `23.6 ms/img`), yet **underperformed `ViT-S Web` on zero-shot AOS** (`FROC25 -2.60 pp`, `LOSO R25 -5.00 pp` / `-7.27 pp` at matched `min_area=64`).
- Running the exact matched **`ViT-L/16 Web LVD-1689M`** arm (`facebook/dinov3-vitl16-pretrain-lvd1689m`, cached locally, `SHA-256: dcb2e451...`, ImageNet normalization) will cleanly separate **two competing hypotheses**:
  1. **Scale hurts cross-dataset thermal transfer** (both `ViT-L Web` and `ViT-L SAT` overfit single-sequence `train400` relative to `ViT-S Web`), **vs.**
  2. **Satellite pretraining domain shift hurts thermal AOS** (`ViT-L Web` beats `ViT-L SAT` on AOS, supporting `LVD-1689M` over `SAT-493M`).
- Either outcome is strongly publishable in **IEEE GRSL** / **Elsevier EAAI** because it rigorously tests — rather than assumes — foundation-model scaling and satellite pretraining for through-foliage thermal SAR.

---

## 5. Artifact Index

- **Structured Repo Exports (`docs/publication/stage_11_2/`):** [`stage_11_2_summary.json`](stage_11_2/stage_11_2_summary.json), [`ir_training_history.csv`](stage_11_2/ir_training_history.csv), [`ir_val600_comparison.csv`](stage_11_2/ir_val600_comparison.csv), [`ir_val600_visibility_pose.csv`](stage_11_2/ir_val600_visibility_pose.csv), [`aos_overall_comparison.csv`](stage_11_2/aos_overall_comparison.csv), [`aos_all_arms_metrics.csv`](stage_11_2/aos_all_arms_metrics.csv), [`aos_loso_comparison.csv`](stage_11_2/aos_loso_comparison.csv), [`aos_per_scene.csv`](stage_11_2/aos_per_scene.csv), [`checkpoint_and_efficiency_inventory.csv`](stage_11_2/checkpoint_and_efficiency_inventory.csv).
- **Local Binary Deliverables (outside Git, under `outputs/stage11_2_vitl_sat493m_dino_unet/`):** `checkpoints/vitl16_sat493m_dino_unet_pseudo_e10.pt` (`12 MB`), `prob_cache/{cal100,val600}_probs.npz`, `aos_prob_cache/vitl16_sat493m_aos_fp32.npz` (`548.5 MiB`, reusable in Stage 11.8), `figures/01..06_*.png`, and `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx` (`9` sheets).
