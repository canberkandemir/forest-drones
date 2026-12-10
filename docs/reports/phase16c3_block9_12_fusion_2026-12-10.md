# Phase 16C.3 — Capacity-Matched DINOv3 Block-9 + Block-12 Feature Fusion

**Date:** 2026-12-10  
**Historical planning item:** `16C.5` (Roadmap Order #4)  
**Status:** Completed bounded single-seed clean-B400 pilot  
**Scope:** Frozen cached DINOv3 ViT-S/16 features only; zero new backbone caches generated; protected `holdout1200` untouched.

## Research question and motivation

Phase 16A.13 established that standalone transformer block 9 produced the strongest ranked detection metrics among single blocks and Full-MVR on nested `train400`, while block 9 and block 12 had low same-patch cosine similarity (`0.2845` RGB) and complementary ground-truth detections. Phase 16C.3 tests whether a **capacity-matched mid/late fusion (`blocks 9 + 12`)** improves high-IoU localization (`AP75`, `IoU>=0.75` coverage) over standalone `block9` and canonical 4-layer `full_mvr` under the protected-partition-clean `clean_train400` manifest.

## Matched protocol

All three arms shared:

- **Training split:** `clean_train400.json` (`400` images, SHA-256 `e67d9d599e90f2db4e8015ff34f4e0d31876104607679d22e279ca3fee1a9a5e`, zero overlap with every protected partition).
- **Initialization and capacity parity:** identical `fcos_initial_sha256` (`41764c7c...95b2e0`), fixed `256` aggregate MVR channels (`branch_dim = 256 / 128 / 64` for 1 / 2 / 4 layers), and exactly **`923,622`** trainable parameters.
- **Training recipe:** 20 epochs, `8,000` optimizer steps / `8,000` exposures, AdamW (`lr=3e-4`, `weight_decay=1e-4`), unchanged shared FCOS head, Smooth L1 log-LTRB regression (`weight=2.0`), all-cell assignment, geometric centerness, seed `20261210`, Apple M4 MPS.
- **Evaluation:** threshold selected strictly on `calibration200` (max recall subject to `FP/image <= 0.425`) and frozen on `val600` (`600` images, `749` GT, `55` released folders).

## Primary `val600` results

| Representation | Layers (`branch_dim`) | AP | AP50 | AP75 | AR@100 | Recall | Precision | F1 | R20 | R40 | FP/img | Thr | Head ms/img |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`block9`** | `[9]` (`256`) | **0.2061** | **0.6206** | **0.0729** | **0.3541** | 0.5461 | **0.6862** | 0.6082 | 0.2414 | 0.4765 | **0.3117** | 0.62 | 11.98 |
| `blocks9_12` | `[9, 12]` (`128`) | 0.1836 | 0.5765 | 0.0589 | 0.3414 | 0.5768 | 0.6438 | 0.6085 | 0.2644 | **0.5059** | 0.3983 | 0.63 | **8.70** |
| `full_mvr` | `[3, 6, 9, 12]` (`64`) | 0.2015 | 0.5909 | 0.0607 | 0.3501 | **0.5888** | 0.6485 | **0.6172** | **0.2816** | 0.4647 | 0.3983 | 0.69 | 9.88 |

Visibility denominators on `val600`: V20 `174`, V40 `170`, V70 `193`, V100 `212`. Size groups: small `1` (`0.0` across all arms; insufficient for small-object inference), medium `210` (`0.3238` / `0.3286` / `0.3048`), large `538` (`0.6338` / `0.6747` / `0.7007`).

## High-IoU coverage and descriptive FROC

| Representation | Raw top-300 IoU50 / IoU75 | Post-NMS IoU50 / IoU75 | Operating IoU75 | FROC IoU50 / IoU75 @ 0.15 | @ 0.25 | @ 0.35 | @ 0.425 FP/img |
|---|---|---|---|---|---|---|---|
| **`block9`** | **0.9332 / 0.5554** | **0.8745 / 0.2136** | **0.1749** | **0.4286 / 0.0694** | 0.5140 / **0.0961** | **0.5768 / 0.1228** | **0.6021 / 0.1402** |
| `blocks9_12` | 0.9132 / 0.4967 | 0.8398 / 0.2069 | 0.1696 | 0.4219 / 0.0481 | 0.5180 / 0.0694 | 0.5567 / 0.0935 | 0.5955 / 0.1055 |
| `full_mvr` | 0.9146 / 0.5474 | 0.8385 / 0.2043 | 0.1629 | 0.4259 / 0.0614 | **0.5407** / 0.0854 | 0.5754 / 0.1015 | 0.5995 / 0.1055 |

All three arms satisfied the `0.425` FP/image operating budget on `val600`. When compared at **matched FP/image** via descriptive FROC, `block9` achieved the highest IoU≥0.75 recall at every tested budget (`0.1402` vs `0.1055` for both `blocks9_12` and `full_mvr` at `0.425` FP/image) and matched or exceeded both multi-layer arms on IoU≥0.50 recall at `0.35` and `0.425` FP/image (`0.6021` vs `0.5995` / `0.5955`).

## Paired overlap and folder-grouped uncertainty (2,000 draws, 55 folders)

| Comparison | Shared / A-only / B-only GT | `ΔAP50` (95% CI) | `ΔAP75` (95% CI) | `ΔRecall` (95% CI) | `ΔFP/img` (95% CI) |
|---|---|---:|---:|---:|---:|
| `blocks9_12 − block9` | 356 / 76 / 53 (`+23`) | **−0.0441** [−0.0832, −0.0023] | −0.0140 [−0.0407, +0.0143] | +0.0307 [−0.0054, +0.0683] | +0.0867 [+0.0160, +0.1592] |
| `blocks9_12 − full_mvr` | 382 / 50 / 59 (`−9`) | −0.0144 [−0.0615, +0.0334] | −0.0018 [−0.0249, +0.0254] | −0.0120 [−0.0469, +0.0227] | 0.0000 [−0.0784, +0.0796] |
| `block9 − full_mvr` | 353 / 56 / 88 (`−32`) | +0.0297 [−0.0134, +0.0727] | +0.0122 [−0.0143, +0.0380] | −0.0427 [−0.0823, −0.0055] | −0.0867 [−0.1597, −0.0099] |

## Interpretation and roadmap decision

1. **Capacity-matched `blocks9_12` did not improve localization or ranking.** It scored lower than `block9` on AP (`0.1836` vs `0.2061`), AP50 (statistically lower across 55 folders, `−0.0441`), AP75 (`0.0589` vs `0.0729`), raw IoU≥0.75 coverage (`49.7%` vs `55.5%`), and IoU≥0.75 FROC at every FP budget, while also trailing `full_mvr` on AP, AP75, and operating recall.
2. **Phase 16C stop condition triggered:** per the Phase 16C roadmap, learned multi-layer weighting is conditional on a positive `9+12` result and is therefore **retired** from the immediate roadmap.
3. **Standalone `block9` remains the strongest single-scale frozen-DINOv3 representation** for ranked quality and high-IoU localization, with an additional **Phase 18 deployment implication**: truncating the frozen ViT-S/16 backbone at block 9 removes 25% of transformer depth without losing ranked detection quality relative to Full-MVR on clean-B400.
4. **Core localization bottleneck confirmed:** across all layer subsets (`block9`, `blocks9_12`, `full_mvr`), clean-B400 frozen FCOS `AP75` remains `0.059–0.073` (vs. `0.3829` for YOLO11s on the same `clean_train400` split). Closing the localization gap requires changing the single-scale patch-16 detector architecture (e.g., DEIMv2-L once CUDA and licensing gates are resolved), not further frozen layer-combination tuning.

## Compute, artifacts, and tracking

- **Training time & peak MPS memory:** `block9` `500.5 s` (`1.08 GiB`), `blocks9_12` `444.6 s` (`1.08 GiB`), `full_mvr` `472.5 s` (`1.10 GiB`). Cached head latency excludes the frozen DINOv3 backbone.
- **Online W&B runs (`group=phase16c3_block9_12_fusion`, zero images/predictions/caches/checkpoints uploaded):**
  - Smoke: `p0tnhqpa`
  - Training: `block9` [`gyuknetp`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/gyuknetp), `blocks9_12` [`c8kzyhx3`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/c8kzyhx3), `full_mvr` [`wweufcrj`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/wweufcrj)
  - Evaluation + native tables/charts: [`m9ang9ev`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/m9ang9ev) (local charts visually inspected; browser dashboard rendering unverified).
- **Local outputs:** `/Users/canberk/Desktop/LogXY/outputs/phase16c3_block9_12_fusion/evaluation_val600/` (`aggregate.json`, `metrics.csv`, `metrics_comparison.png`, `froc_comparison.png`, `coverage_and_overlap.png`, local prediction JSONs).
- **Limitations:** single seed (`20261210`), `val600` is image-disjoint (not proven scene-disjoint) and previously examined across prior development phases, and `holdout1200` was not evaluated.
