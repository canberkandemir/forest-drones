# Stage 11.4 — DINOvTree Architecture, Forest Representation Learning, and Transfer Learning Investigation

**Date:** December 23, 2026
**Status:** `COMPLETED_AWAITING_APPROVAL`
**Owner:** Canberk Kandemir (fully independent local execution on Apple M4 MPS, FP32; no external code or GPU dependency)
**W&B Tracking:** Online run [`mxhetvsq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/mxhetvsq) (final full-suite evaluation, `ir_global_collapse` training, aggregate tables, native bar charts, and `29`-sheet cumulative workbook); initial 8-arm training run [`nk3ht4ex`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/nk3ht4ex)
**Cumulative Publication Workbook:** `LogXY_Publication_Benchmark_Stage11_4.xlsx` (`29` sheets, `SHA-256: a23421c9b9ec400562a69e97158288938855b50695cfa1f8d4b9334bb3479a9c`, stored outside Git)
**Preserved Artifacts (byte-identical):** 116-sheet internship workbook (`0d78e120...`), Stage 11.2 9-sheet workbook (`8d1543c8...`), Stage 11.3 20-sheet workbook (`e1de0e68...`), frozen 225-entry bibliography [`docs/literature/references.bib`](../literature/references.bib), and all Stage 16C/11.2/11.3 checkpoints.
**Protected Split Status:** ForestPersons `test.json`, ForestPersonsIR `test1376`, and AOS `TEST` (`F0–F7, F9, F11`) remained **strictly locked and unaccessed**.
**Next Stage Gate:** **Stage 11.5 (ViT vs. ConvNeXt-Tiny)** was **not** started and awaits explicit approval.

---

## 1. Executive Summary

Stage 11.4 independently audits **`RolnickLab/DINOvTree`** (`arXiv:2603.23669`, ECCV 2026) — recommended by Dr. Davide Baroli as a forest-specific DINOv3 adaptation — and evaluates whether (a) its forest-fine-tuned `ViT-B/16` weights (`dinovtreeb_quebectrees.pth`) and (b) its learnable-query cross-attention design transfer to dense aerial person detection across **ForestPersons RGB** (scene-disjoint `protocol_v8`), **ForestPersonsIR thermal**, and **real Airborne Optical Sectioning (AOS) thermal** (`Zenodo 4024677`, canonical `MR-25`).

**Key verified conclusions:**

1. **DINOvTree *does* fully fine-tune its DINOv3 ViT-B/16 backbone** (`freeze_backbone = False` in the official repository, `lr_backbone = 2.5e-5`, `lr_head = 5e-5`, `50` epochs on Quebec Trees at `1.9 cm/px`). Relative L2 drift versus generic `facebook/dinov3-vitb16-pretrain-lvd1689m` grows smoothly from `1.66%` (Block 1 QKV) to `2.96%` (Block 12 QKV), reshaping deep representations (AOS linear CKA drops `0.9009` at B3 → `0.6774` at B12). All `211` backbone tensors map losslessly into HuggingFace `DINOv3ViTModel` (`0` missing non-RoPE keys, `max|k_bias| = 0.0`, `mask_token` reshaped `[1, 768] → [1, 1, 768]`).
2. **Task heads are *not* transferable person detectors.** DINOvTree's `14,201,103` head parameters (`mlp_cls`, `mlp_height`, single-query cross-attention, 14-class species classifier, height regressor) collapse `H×W` patches to a single global vector. Native attention probes confirm a rigid **tree-crown center prior** on RGB, positive AOS, and empty-forest scenes alike.
3. **Strongest positive finding — RGB false-positive suppression:** On scene-disjoint **ForestPersons RGB `eval200`**, replacing generic `ViT-B/16 Web` with `DINOvTree-B QT` (Arm C vs. Arm A, identical `3,120,889` trainable decoder parameters) **cuts FP/img by `−0.1200`** (`0.345 → 0.225`, paired bootstrap 95% CI `[−0.195, −0.050]`, `p = 0.000`), while raising `AP` (`0.1573 → 0.2679`, `+11.06 pp`), `AP50` (`0.4710 → 0.6369`, `+16.59 pp`), `AP75` (`0.0922 → 0.1826`), `P50` (`0.6714 → 0.7619`), `F1_50` (`0.6573 → 0.7059`), and `FROC25@0.425` (`0.7991 → 0.8356`). Recall change `ΔR50 = +0.0137` is not significant (`p = 0.639`). Note that independent calibration selected slightly different post-processing rules per RGB arm, so threshold interaction partially affects the operating-point FP gap.
4. **ForestPersonsIR thermal — modest ranked gains, flat operating point:** All 4 arms selected the identical calibration rule (`mask_thr=0.30, min_area=64, p90, score_thr=0.99`) and achieved identical `R50 = 0.9467` (`p = 1.0`). `DINOvTree-B QT` edged generic `ViT-B Web` on ranked metrics (`AP +1.60 pp`, `AP25 +2.21 pp`, `AP50 +0.85 pp`, `AP75 +0.91 pp`, `R25 0.9800 → 0.9900`, `R70 0.8286 → 0.8571`), with `FP50` `0.1900 → 0.1833` (`p = 0.631`).
5. **Spatial-preserving vs. global-collapse attention:** Adding our spatial-preserving `SpatialQueryCrossAttentionAdapter` (`K=8`, `heads=4`, `+399,106` params) improved **generic Web RGB** (`AP50 0.4710 → 0.6074`, `R50 0.6438 → 0.6712`, `ns`) and gave `Arm D` the best RGB `AP75` (`0.2234`), but was neutral on IR (`AP +0.47 pp` Web / `+0.02 pp` QT) and did not beat `Arm C` on RGB `AP50`/`FP50`. By contrast, the **global-collapse diagnostic** (`GlobalQueryCollapseAdapter`, mimicking DINOvTree's native single-query pooling) degraded ranked IR performance (`AP50: 0.9122 → 0.8707`, **`−4.15 pp`**; `AP75: 0.7769 → 0.7380`, **`−3.89 pp`**; `AP: 0.6520 → 0.6248`), confirming global pooling hurts dense localization (high `cal_dice=0.8655` remains only because untouched `f4/f8` U-Net skips carry local pixels).
6. **Real AOS zero-shot transfer (`MR-25`) — higher ranked AP, *worse* empty-forest FPs:** `DINOvTree-B QT` improved pooled ranked AOS metrics over `ViT-B Web` (`FROC25: 0.9531 → 0.9635`, `AP25: 0.9598 → 0.9723`, `AP50: 0.1062 → 0.1572`, `+5.10 pp`), **but** at calibrated 6-fold LOSO thresholds (`≤0.425` cal FP/img) it **overshot the FP budget** (`LOSO FP25: 0.4333 → 0.5000` for Arm C, `0.5333` for Arm D), **nearly doubled empty-forest FPs** (`0.1333 → 0.2167` for C, `0.1000 → 0.2167` for D), gave zero LOSO recall gain (`ΔR25 = 0.0000`, `p = 1.0`), and collapsed on `Single_A` `VALID O6` (`R25 0.6818 → 0.2273`).
7. **Preserved winners unchanged:** Neither `ViT-B/16 Web` nor `DINOvTree-B QT` displaces **`ViT-S/16 Web (16C.7)`** as the zero-shot AOS Pareto winner (`FROC25=0.9948`, `LOSO R25=0.9750`, `FP25=0.3333`, `empty_FP=0.0000`, `~4.6×` faster) or **`ViT-L/16 SAT-493M (11.2)`** on IR/AOS `AP50` (`IR AP75=0.8195`, `AOS AP50=0.3223`, `empty_FP=0.0000`).

---

## 2. Scientific & Architectural Audit of DINOvTree

Source verified from [`RolnickLab/DINOvTree`](https://github.com/RolnickLab/DINOvTree), HuggingFace [`jannikend/dinovtree`](https://huggingface.co/jannikend/dinovtree), and [`arXiv:2603.23669`](https://arxiv.org/abs/2603.23669):

- **Training regime:** `freeze_backbone = False` in `dinovtree.py`; full fine-tuning on NVIDIA H100 (`50` epochs, `batch_size=64`, `AdamW(weight_decay=0)`, `lr_head=5e-5`, `lr_backbone=2.5e-5`, cosine decay, DWA multi-task loss combining species cross-entropy and Smooth-L1 height regression, D4 square-symmetry augmentation).
- **Task-head architecture:** Final-layer tokens + `[CLS]` → `LayerNorm → Residual MLP → LayerNorm → + 2D Sine PE` → `1` learnable query per task → `8`-head cross-attention collapsing all `H×W` patches into a single global vector (`concat([CLS, task])` for species; `task_token_only + ReLU` for height).
- **Checkpoint inventory** (full table in [`stage_11_4/checkpoint_transfer_inventory.csv`](stage_11_4/checkpoint_transfer_inventory.csv)):

| Checkpoint | Biome | Downloaded | Size (bytes) | SHA-256 | Selected |
|---|---|---|---:|---|---|
| `dinovtreeb_quebectrees.pth` | Temperate forest (Quebec, `1.9 cm/px`, 14 species) | Yes | `399,673,619` | `3ca1cae2bd42dfedb30e4319a7a7e9bf0b3a820b4435c7e8b2f4e195ad9be921` | **Yes** (closest biome to ForestPersons & Austrian AOS) |
| `dinovtreeb_bci.pth` | Tropical forest (Panama, `4.0 cm/px`, 21 families) | No | `399,714,707` | `9f38c13c5cbeca8686ae53e79cd0cbfb94f7a54a72ca9bcf6007ab682fe3306f` | No (inventoried only) |
| `dinovtreeb_quebecplantations.pth` | Boreal plantation (Quebec) | No | `399,638,083` | `44e3f2c85b78b9feda74258f937c775a7b835957a75dad5c9179455050540e8a` | No (inventoried only) |
| `facebook/dinov3-vitb16-pretrain-lvd1689m` | Generic Web (LVD-1689M) | Yes | `342,662,192` | `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b` | **Yes** (matched control backbone) |

- Note: `facebook/dinov3-vitb16-pretrain-sat493m` does **not** exist on HuggingFace (returns `404`). The BIRCH-Trees dataset (`jannikend/birch-trees`) was inventoried only and **not** downloaded.
- **Compatibility matrix** ([`stage_11_4/compatibility_matrix.csv`](stage_11_4/compatibility_matrix.csv)): `85,697,280` backbone parameters (`211` tensors) map losslessly into HF `DINOv3ViTModel` (`max|k_bias| = 0.0`, `0` missing non-RoPE keys, `embeddings.mask_token` reshaped `[1, 768] → [1, 1, 768]`). `14,201,103` task-head parameters are **rejected** for detection and inspected only via the frozen `NativeDINOvTreeAttentionProbe`.
- **Per-block relative L2 fine-tuning drift** ([`stage_11_4/backbone_weight_drift.csv`](stage_11_4/backbone_weight_drift.csv)): `patch_embed_w = 2.4321%`, `cls_token = 1.0455%`, `register_tokens = 0.9364%`, `final_norm_w = 0.0929%`; Block 1→12 QKV drift `1.657% → 2.963%`, MLP-up `1.951%–3.070%`, MLP-down `1.654%–2.340%`.

---

## 3. Experimental Protocol & Implementation

Reusable modules & portable configs added without altering any historical model:
- [`src/forestpersons/segmentation/dinovtree_transfer.py`](../../src/forestpersons/segmentation/dinovtree_transfer.py): checkpoint auditor, lossless `Meta → HF` mapper (with `k_proj` bias guard), `PositionEmbeddingSine2D`, `NativeDINOvTreeAttentionProbe`, `SpatialQueryCrossAttentionAdapter` (zero-initialized `tanh(alpha)` reverse cross-attention preserving `(H, W)`), `GlobalQueryCollapseAdapter` diagnostic, and `DinoUNetWithQueryAdapter`.
- [`configs/publication/stage_11_4_dinovtree_transfer.json`](../../configs/publication/stage_11_4_dinovtree_transfer.json) & [`stage_11_4_cuda_cluster_template.sh`](../../configs/publication/stage_11_4_cuda_cluster_template.sh).
- [`scripts/run_stage11_4_dinovtree_investigation.py`](../../scripts/run_stage11_4_dinovtree_investigation.py): matched 4-arm `ViT-B/16` protocol (`hidden_size=768`, blocks `(3,6,9,12)`, ImageNet norm, `256×320`, FP32, frozen backbone, `10` epochs, `batch_size=4`, `AdamW lr=3e-4, wd=1e-4`, `grad_clip=5.0`, `seed=20261210`).
  - **Trainable params:** Arms A/C (`DinoUNetInspired`) = `3,120,889`; Arms B/D (`DinoUNetWithQueryAdapter`, `K=8, heads=4`) = `3,519,995` (`+399,106`); Global-collapse diagnostic = `3,253,753`.
  - **Execution provenance:** All 8 real decoder arms (`rgb_*`, `ir_*`) were trained in exact FP32 (`max_abs_diff=0.00e+00`) in initial W&B run `nk3ht4ex` (`cal_dice`: RGB `A=0.6369, B=0.6571, C=0.6120, D=0.6139`; IR `A=0.8648, B=0.8650, C=0.8635, D=0.8634`) and reloaded identically via `--skip-cached` in final run `mxhetvsq` (`1098.3 s`) alongside fresh `ir_global_collapse` training (`134.6 s`, `loss=0.1928`, `cal_dice=0.8655`, `eq=0.00e+00`), after re-hydrating iCloud-evicted local venv/dataset files and fixing a shared-backbone `.cpu()` device bug.

---

## 4. Quantitative Results

### 4.1 ForestPersons RGB — Scene-Disjoint `protocol_v8` (`train400 → cal100 → eval200`, `box_mask`)

Source: [`stage_11_4/rgb_4arm_results.csv`](stage_11_4/rgb_4arm_results.csv).

| Arm | Selected Rule (`cal ≤ 0.425`) | `AP` | `AP25` | `AP50` | `AP75` | `R25` | `R50` | `P50` | `F1_50` | `FP50/img` | `FROC25` | `FROC50` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: ViT-B Web + Dino U-Net** | `0.7 / 64 / p90 / 0.99` | 0.1573 | 0.7357 | 0.4710 | 0.0922 | 0.7991 | 0.6438 | 0.6714 | 0.6573 | 0.3450 | 0.7991 | 0.6438 |
| **B: ViT-B Web + SpatialQuery** | `0.7 / 48 / mean / 0.95` | 0.2556 | 0.7804 | 0.6074 | 0.1847 | **0.8174** | **0.6712** | 0.7033 | 0.6869 | 0.3100 | 0.8219 | 0.6758 |
| **C: DINOvTree-B QT + Dino U-Net** | `0.6 / 64 / mean / 0.95` | **0.2679** | 0.7929 | **0.6369** | 0.1826 | 0.7671 | 0.6575 | **0.7619** | **0.7059** | **0.2250** | **0.8356** | **0.6986** |
| **D: DINOvTree-B QT + SpatialQuery** | `0.7 / 64 / mean / 0.95` | 0.2528 | **0.7985** | 0.6183 | **0.2234** | 0.7763 | 0.6438 | 0.7231 | 0.6812 | 0.2700 | 0.8311 | 0.6712 |

Paired bootstrap (`B=2,000`, [`stage_11_4/paired_bootstrap_ci.csv`](stage_11_4/paired_bootstrap_ci.csv)):
- **`C − A` (Transfer on Base):** `ΔFP50/img = −0.1200` (`[−0.1950, −0.0500]`, **`p = 0.000`**); `ΔR50 = +0.0137` (`[−0.0370, +0.0676]`, `p = 0.639`).
- **`B − A` (SpatialQuery on Web):** `ΔR50 = +0.0274` (`p = 0.291`), `ΔFP50/img = −0.0350` (`p = 0.375`).
- **`D − C` (SpatialQuery on DTree):** `ΔR50 = −0.0137` (`p = 0.654`), `ΔFP50/img = +0.0450` (`p = 0.232`).

### 4.2 ForestPersonsIR Thermal (`train400 → cal100 → val600`, Otsu pseudo-mask) & Collapse Diagnostic

Source: [`stage_11_4/ir_4arm_results.csv`](stage_11_4/ir_4arm_results.csv) and [`ir_spatial_collapse_diagnostic.csv`](stage_11_4/ir_spatial_collapse_diagnostic.csv). All arms selected identical `mask_thr=0.30, min_area=64, p90, score_thr=0.99`.

| Arm | `AP` | `AP25` | `AP50` | `AP75` | `R25` | `R50` | `R75` | `P50` | `F1_50` | `FP50/img` | `R20` | `R70` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: ViT-B Web + Dino U-Net** | 0.6520 | 0.9529 | 0.9122 | 0.7769 | 0.9800 | 0.9467 | 0.8617 | 0.8328 | 0.8861 | 0.1900 | 0.9577 | 0.8286 |
| **B: ViT-B Web + SpatialQuery** | 0.6567 | 0.9541 | 0.9135 | 0.7785 | 0.9800 | 0.9467 | 0.8667 | 0.8353 | 0.8875 | 0.1867 | 0.9577 | 0.8286 |
| **C: DINOvTree-B QT + Dino U-Net** | 0.6680 | **0.9750** | **0.9207** | **0.7860** | **0.9900** | 0.9467 | **0.8683** | **0.8378** | **0.8889** | **0.1833** | 0.9577 | **0.8571** |
| **D: DINOvTree-B QT + SpatialQuery** | **0.6682** | 0.9740 | 0.9186 | 0.7849 | **0.9900** | 0.9467 | 0.8667 | 0.8328 | 0.8861 | 0.1900 | 0.9577 | **0.8571** |
| *Diag: Global Query Collapse (Web)* | *0.6248* | *0.9405* | *0.8707* | *0.7380* | *0.9833* | *0.9417* | *0.8650* | *0.8284* | *0.8814* | *0.1950* | *0.9671* | *0.8571* |

All IR paired bootstrap contrasts were non-significant (`C − A`: `ΔR50=0.000, p=1.0`, `ΔFP50=−0.0067, p=0.631`). Compared against Stage 11.3 references at `area=64`, **`ViT-L SAT-493M` (`AP=0.6827, AP75=0.8195, R50=0.9733`) still leads IR**.

### 4.3 Real AOS Thermal Zero-Shot Transfer (`Zenodo 4024677`, `40` non-TEST vps, canonical `MR-25 N=16, R=5.5`)

Source: [`stage_11_4/aos_4arm_mr25_summary.csv`](stage_11_4/aos_4arm_mr25_summary.csv) and [`aos_4arm_loso.csv`](stage_11_4/aos_4arm_loso.csv).

| Model / Reference | Pooled `FROC25@0.425` | `AP25` | `AP50` | 6-Fold LOSO `R25` | LOSO `FP25` | LOSO `empty_FP` |
|---|---:|---:|---:|---:|---:|---:|
| **A: ViT-B Web + Dino U-Net (MR-25)** | 0.9531 | 0.9598 | 0.1062 | 0.9347 | 0.4333* | 0.1333 |
| **B: ViT-B Web + SpatialQuery (MR-25)** | 0.9531 | 0.9601 | 0.1050 | 0.9347 | 0.4333* | 0.1000 |
| **C: DINOvTree-B QT + Dino U-Net (MR-25)** | 0.9635 | 0.9723 | 0.1572 | 0.9355 | 0.5000* | 0.2167 |
| **D: DINOvTree-B QT + SpatialQuery (MR-25)** | 0.9583 | 0.9676 | 0.1530 | 0.9347 | 0.5333* | 0.2167 |
| *ViT-S Web — MR-25 (16C.7 ref)* | ***0.9948*** | ***0.9837*** | *0.3143* | ***0.9750*** | ***0.3333*** | ***0.0000*** |
| *ViT-L SAT-493M — MR-25 (11.2 ref)* | *0.9688* | *0.9603* | *0.3223* | *0.9250* | *0.4667\** | ***0.0000*** |
| *ViT-L Web — MR-25 (11.3 ref)* | *0.9427* | *0.9288* | *0.0568* | *0.9297* | *0.6333\** | ***0.0000*** |
| *Thermal YOLO11s — MR-25 (ref)* | *0.4063* | *0.6365* | ***0.4649*** | *0.3777* | *0.5667\** | *0.0500* |

*\*Exceeds the `0.425` FP/image target budget at the held-out LOSO operating point.* Note also `Single_A` collapse on `VALID O6` under DINOvTree (`C: R25=0.2273, FROC25=0.0455` vs. `A: R25=0.6818, FROC25=0.6818`). Paired LOSO `30`-vp bootstrap (`C − A`): `ΔR25 = 0.0000` (`p = 1.0`), `ΔFP25 = +0.0667` (`p = 0.638`).

---

## 5. Feature Representation, Vegetation Clutter & Attention Diagnostics

- **Layer-wise person-vs-background centroid AUROC** ([`stage_11_4/feature_person_bg_separation.csv`](stage_11_4/feature_person_bg_separation.csv)):
  - **RGB (`eval200`, 60 strat):** Stage-3 slightly favors DINOvTree (`0.8715` vs `0.8614`), Stage-4 slightly favors Web (`0.8882` vs `0.8760`).
  - **IR (`val600`, 60 strat):** DINOvTree leads Stages 1–3 (`B9: 0.9827` vs `0.9726`, cos-dist `0.4384` vs `0.3092`); Web leads Stage-4 (`0.9837` vs `0.9800`).
  - **AOS (`pos_30vp`):** Web leads Stage-4 (`0.9458` vs `0.9228`); linear CKA confirms strong deep divergence (`B3=0.9009`, `B6=0.8959`, `B9=0.7411`, `B12=0.6774`, [`feature_linear_cka.csv`](stage_11_4/feature_linear_cka.csv)).
- **Empty-forest vegetation clutter** ([`stage_11_4/empty_forest_vegetation_fp.csv`](stage_11_4/empty_forest_vegetation_fp.csv)): At `thr=0.30`, raw single-view `comp_ge64/img` slightly dipped under DINOvTree (`F8: 6.4 → 5.4`, `F10: 8.8 → 8.0`), yet `F10` high-confidence tail activation grew (`frac_px≥0.30: 0.02525 → 0.03077`), driving higher **calibrated** `empty_FP_at_thr` (`0.1333 → 0.2167`) on sun-warmed bare branches.
- **Qualitative attention maps** (`05_attention_maps_and_probmaps.png`, stored locally under `outputs/stage11_4_dinovtree_investigation/figures/`): Native DINOvTree `CLS` and `Height` queries exhibit a rigid **center-image tree-crown prior** even on off-center AOS person clusters and empty forest `F8`. By contrast, Arm D's adapted `SpatialQuery` shifts attention away from the center toward ground/foreground regions (including warm ground clutter on `F8`).
- **Explicit non-boundary-claim caveat:** Because ForestPersons, ForestPersonsIR, and Zenodo `4024677` lack independent pixel-level human silhouette masks, **no boundary accuracy claim is made in Stage 11.4**. Independent non-circular boundary evaluation belongs exclusively to **Stage 11.8**.

---

## 6. Local Figures (Outside Git)

Stored under `outputs/stage11_4_dinovtree_investigation/figures/` (not tracked in Git):
1. `01_dinovtree_weight_drift_by_block.png` — Per-block relative L2 drift (`dinovtreeb_quebectrees.pth` vs `ViT-B/16 Web`).
2. `02_rgb_and_ir_4arm_comparison.png` — Controlled 4-arm `ViT-B/16` bars on RGB `eval200` and IR `val600`.
3. `03_aos_mr25_4arm_vs_baselines.png` — Real AOS `MR-25` pooled `FROC25` & 6-fold LOSO `R25` vs preserved baselines.
4. `04_feature_sep_collapse_and_veg_fp.png` — Layer-wise AUROC, spatial-collapse diagnostic, and empty-forest clutter.
5. `05_attention_maps_and_probmaps.png` — Native DINOvTree `CLS`/`Height` attention vs Arm D `SpatialQuery` & FP32 prob maps.

---

## 7. Limitations & Recommendation for Stage 11.5

**Limitations:** Single seed (`20261210`); `256×320` resolution; only the temperate Quebec Trees checkpoint was tested (tropical BCI & boreal plantations remain inventoried only); independent RGB calibration yielded slightly different operating thresholds across arms; no pixel-level silhouette GT exists for boundary accuracy claims; small AOS `30`-vp positive sample limits paired bootstrap power.

**Recommendation:** Do **not** replace `ViT-S/16 Web` (AOS) or `ViT-L/16 SAT-493M` (IR) with `DINOvTree-B QT` in the primary thermal publication pipeline. Retain **`DINOvTree-B QT`** as a **strong secondary finding for RGB canopy false-positive reduction (`FP50 −0.120, p = 0.000`)** and keep the native-attention center-prior failure figure for discussion. Proceed (upon explicit approval) to **Stage 11.5 — Matched `ViT-S/16` Web vs. `ConvNeXt-Tiny` Web (`facebook/dinov3-convnext-tiny-pretrain-lvd1689m`) with `DinoUNetInspired`**, which directly tests whether a hierarchical convolutional DINOv3-distilled backbone (`~27.8M`) matches `ViT-S/16`'s Pareto-optimal AOS performance with lower latency and cleaner spatial bias.
