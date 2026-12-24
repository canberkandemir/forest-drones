# Stage 11.12D — Satellite-Pretrained Cross-Modal Teacher–Student Distillation for AOS

- **Date:** 2026-12-24
- **Experiment ID:** `publication_stage_11_12d_sat_cross_modal_distill`
- **Status:** `COMPLETED_AWAITING_APPROVAL` (**frozen winner unchanged; stopped before Stage 11.12E**)
- **Primary Hardware:** Apple MacBook Pro M4 (16 GB unified memory, MPS, exact FP32 at `256×320`)
- **Live Online W&B Tracking:** Training curves [`fyb19zjq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/fyb19zjq) · Final evaluation run [`1r8c83fa`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/1r8c83fa) (group `publication_stage_11_12d_sat_cross_modal_distill`; note: final table/chart finish returned transient CoreWeave HTTP 500 during API authentication; all local CSVs, JSON, PNGs, checkpoints, and the 121-sheet workbook completed cleanly and passed SHA-256 verification).
- **Cumulative Workbook:** `LogXY_Publication_Benchmark_Stage11_12D.xlsx` (**121 sheets**, `SHA-256: 4db208f0d722caa6c1d7a34bc4325ea1e78bbbb5098866ac9964263a57f65993`; all **13 prior workbooks** verified byte-identically).
- **Protected Splits & Guardrails:** Zero access to `ForestPersonsIR test1376`, `ForestPersons test.json`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, or `AIResQ_Benchmark.zip`. Bibliographies preserved unchanged (`225` internship / `237` publication). `frozen_winner_changed = false` (`vits16_pseudo_16c7, min_area=64`).

---

## 1. Motivation and Controlled Architecture

Previous Stage 11.6–11.7 distillation experiments (`ViT-S/16 Web → ViT-S/16 Web`) improved synthetic boundary fidelity (`vis_BIoU`) and `OOF` feature alignment, but degraded real `ForestPersonsIR val600` recall (`0.9467 → 0.9233 / 0.9133`), fragmented real human bodies (`fragmented_gt: 8 → 17 / 26`), and hurt zero-shot `POP dev200` generalization. Stage 11.12D tests whether **satellite-pretrained `DINOv3 ViT-L/16 SAT-493M`** (`1024`-d) serves as a stronger cross-representation teacher (`R0_single_view` sharp LWIR → `10` canonical `MR-18C` AOS integral modes) than both the prior `ViT-S/16 Web` (`384`-d) teacher and a **mandatory capacity-matched `ViT-L/16 Web`** (`1024`-d) control.

### Non-Invasive Training-Only Cross-Dimensional Bridge
The inference architecture `src/forestpersons/segmentation/dino_unet.py` was **never modified**. Cross-dimensional alignment is handled solely during training by `CrossDimDistillationBridge` (`src/forestpersons/segmentation/sat_cross_modal_distillation.py`):
- **Pyramid projections (`pyramid_projs`):** `4 × Conv2d(c, c, 1, bias=True)` for `c ∈ (32, 64, 128, 256)`, near-identity initialized (**`87,520` params**).
- **Semantic projections (`semantic_projs`):** `4 × [Conv2d(128, 1024, 1, bias=False) + GroupNorm(32, 1024)]` mapping trainable student fused adapter features (`128`-ch resized to `16×20`) into frozen `ViT-L` `1024`-d semantic space (**`532,480` params**).
- **Total training-only bridge overhead:** **`620,000` parameters** (`0` added inference parameters or latency).
- **Official normalization preserved per backbone:** `SAT-493M` (`[0.43, 0.411, 0.296] / [0.213, 0.156, 0.143]`) for `ViT-L SAT-493M`; `ImageNet` for `ViT-S Web` and `ViT-L Web`.
- **Teacher detachment & parity:** All teacher features and soft probability maps used for foreground weighting (`alpha_fg = 4.0`) are strictly detached (`0` GT labels leak into distillation). Non-invasive adapter extraction matched `encode_from_semantic_grids` bit-identically (`max_abs_diff = 0.0`).

### Controlled Zero-Leakage Protocol
- **6-fold scene-disjoint LOSO (`O1..O6`):** Each fold trains on the 5 non-held-out positive scenes (`250` unlabeled pairs/fold across 10 `MR-18C` modes). The held-out scene, empty scenes (`F8`, `F10`), and all protected `TEST` flights are strictly excluded from distillation.
- **Training schedule:** `10` epochs, `batch_size = 4`, `distill_bs = 4`, `AdamW(lr=3e-4, wd=1e-4)`, `grad_clip = 5.0`, `seed = 20261210` (plus `20261211`, `20261212` for fold `O6` stability repeats). All `26` main training checkpoints and `4` extra `O6` multi-seed checkpoints completed cleanly with exact FP32 cached semantic grids.
- **Reused matched controls:** `Ref ViT-S 16C.7` (`2fede9b9...`), `Arm 0` (Stage 11.6 non-distilled), `Arm 1` (Stage 11.6 `ViT-S` feature KD), and `Arm 2` (Stage 11.7 `ViT-S` contrastive KD).
- **Teacher checkpoints verified (SHA-256):** `ViT-L SAT-493M` (`c64d1454...`), `ViT-L Web` (`306ebcc7...`), `ViT-S Web 16C.7` (`2fede9b9...`).

---

## 2. Primary Results Across All Four Benchmarks

### 2.1 ForestPersonsIR `val600` (Matched `min_area = 64`) & Body-Fragmentation Taxonomy

| Arm | Fold | `R50` | `AP` | `AP50` | `AP75` | `F1@50` | `FP50/img` | `≤0.425` | `Frag GT` | `Loc Err` | `Warm FP` |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| Ref: ViT-S 16C.7 | all | 0.9550 | 0.6673 | 0.9237 | 0.7938 | 0.8445 | 0.3067 | Yes | 8 | 30 | 150 |
| Arm 0: No-KD ViT-S (11.6) | all | 0.9467 | 0.6580 | 0.9071 | 0.7797 | 0.8286 | 0.3383 | Yes | 11 | 39 | 161 |
| Arm 1: ViT-S Feat KD (11.6) | O6 | 0.9233 | 0.5962 | 0.8718 | 0.7169 | 0.8445 | 0.2633 | Yes | 17 | 53 | 103 |
| Arm 2: ViT-S Ctr KD (11.7) | O6 | 0.9133 | 0.5547 | 0.8169 | 0.6523 | 0.8386 | 0.2650 | Yes | 26 | 61 | 89 |
| **Arm 3: SAT→ViT-S Feat (FG)** | O6 | **0.9617** | **0.7067** | **0.9469** | **0.8488** | 0.8214 | 0.3800 | Yes | **8** | 27 | 191 |
| Arm 3u: SAT→ViT-S Unif (`α=0`) | O6 | 0.9417 | 0.6862 | 0.9259 | 0.8376 | 0.8309 | 0.3250 | Yes | 8 | 35 | 154 |
| Arm 4: SAT→ViT-S Ctr (FG) | O6 | 0.9483 | 0.6558 | 0.9126 | 0.7907 | 0.8270 | 0.3450 | Yes | 11 | 39 | 164 |
| Arm 5: SAT→ViT-S Comb (FG) | O6 | 0.9433 | 0.6580 | 0.9141 | 0.7852 | **0.8460** | 0.2867 | Yes | 10 | 37 | 130 |
| Arm 6: Web→ViT-S Ctrl (FG) | O6 | 0.9650 | 0.6913 | 0.9381 | 0.8365 | 0.7835 | **0.4983** | **No** | 7 | 24 | 262 |
| Arm 7: SAT→SAT Pilot (O6) | O6 | 0.9650 | 0.6590 | 0.9141 | 0.7981 | 0.8230 | 0.3800 | Yes | 13 | 34 | 187 |

- **`Arm 3` eliminates the Stage 11.6–11.7 IR recall collapse:** `R50` rises to **`0.9617`** (`+1.50 pp` vs `Arm 0`, `p_holm = 0.0080`; `+3.83 pp` vs `Arm 1`, `p_holm = 0.0016`), `AP75` jumps to **`0.8488`**, and `fragmented_gt` drops from `17/26` back to **`8`** (matching `16C.7`), while staying within the `0.425` FP budget (`FP50 = 0.3800`).
- **Pretraining matters (vs matched `Arm 6 Web Ctrl`):** `Arm 6` matches `Arm 3` recall (`0.9650 vs 0.9617, p_holm = 0.5451`), **but** violates the FP budget (`0.4983` vs `0.3800`; `Arm 3 − Arm 6 ΔFP50 = −0.1183, p_holm = 0.0016`) due to warm-glare false positives (`262 vs 191`).
- **FG-aware (`Arm 3`) vs Uniform (`Arm 3u`, `O6`):** Foreground weighting significantly increases IR recall (`+2.00 pp`, `p_holm = 0.0016`), with a modest FP trade-off (`+0.0550`, `p_holm = 0.0036`) and no statistically significant difference in `frag_plus_dup` (`p_holm = 1.0`).

### 2.2 Real AOS `Zenodo 4024677` (`40` Non-TEST Viewpoints, Strict OOF 6-Fold LOSO)

| Arm | Eval Mode | `R25 micro` | `R25 macro` | `R50` | `FROC25` | `FROC50` | `AP50` | `FP25` | `≤0.425` | `Empty FP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| Ref: ViT-S 16C.7 | fold_all | **0.9844** | 0.9750 | 0.5513 | **0.9948** | 0.0885 | 0.3143 | 0.3333 | Yes | **0.0000** |
| Arm 0: No-KD ViT-S | fold_all | 0.9792 | **0.9774** | 0.4468 | 0.9844 | 0.0938 | 0.2228 | **0.2667** | Yes | **0.0000** |
| Arm 1: ViT-S Feat KD | strict_oof_loso | 0.9635 | 0.9505 | 0.3093 | 0.9740 | 0.0833 | 0.1235 | 0.4333 | No | 0.0667 |
| Arm 2: ViT-S Ctr KD | strict_oof_loso | 0.9531 | 0.9523 | 0.4835 | 0.9583 | 0.1094 | 0.2582 | 0.4000 | Yes | 0.2667 |
| **Arm 3: SAT→ViT-S Feat (FG)** | strict_oof_loso | 0.9375 | 0.9273 | **0.7187** | 0.9531 | 0.3698 | **0.6111** | 0.3333 | Yes | **0.0000** |
| Arm 3u: SAT→ViT-S Unif (`α=0`) | fold_O6 | 0.8750 | 0.8138 | 0.5013 | 0.9479 | 0.1979 | 0.4078 | 0.3667 | Yes | 0.2667 |
| Arm 4: SAT→ViT-S Ctr (FG) | strict_oof_loso | 0.9479 | 0.9439 | 0.5637 | 0.9531 | 0.1615 | 0.3345 | 0.4667 | No | 0.1500 |
| Arm 5: SAT→ViT-S Comb (FG) | strict_oof_loso | 0.8802 | 0.8349 | 0.6063 | 0.9427 | **0.3906** | 0.5760 | 0.3333 | Yes | 0.2167 |
| Arm 6: Web→ViT-S Ctrl (FG) | strict_oof_loso | 0.9010 | 0.8489 | 0.4595 | 0.9740 | 0.1042 | 0.2757 | **0.2667** | Yes | 0.0833 |
| Arm 7: SAT→SAT Pilot (O6) | fold_O6 | 0.9583 | 0.9549 | 0.6266 | 0.9635 | 0.1510 | 0.4279 | 0.4667 | No | **0.0000** |

- **Breakthrough AOS localization under `SAT-493M` teacher:** **`Arm 3`** nearly doubles strict AOS **`AP50`** over `16C.7` (`0.3143 → 0.6111`), triples `Arm 0` (`0.2228 → 0.6111`), quintuples `Arm 1` (`0.1235 → 0.6111`), and beats matched `Arm 6 Web Ctrl` (`0.2757 → 0.6111`) while maintaining **`empty_FP = 0.0000`** and **`FP25 = 0.3333`**. All 4 scene-level `AP50` contrasts win **`6/6` scenes** (`p_exact_signflip = 0.03125`, `p_holm = 0.0012–0.0016`). **`Arm 3`** also pushes `LOSO R50` to **`0.7187`** and `FROC50@0.425` to **`0.3698`** (`4.2×` `16C.7`).
- **Honest SAR trade-off (reason winner stays frozen):** On primary SAR detection recall (`R25`), `Arm 3` (`0.9375` micro / `0.9273` macro) trails frozen `16C.7` (`0.9844 / 0.9750`; viewpoint `p_holm = 0.0016`, scene `p_exact = 0.125`) and `Arm 0` (`0.9792 / 0.9774`). Because SAR prioritizes maximum `R25` under `≤0.425` FP, **`frozen_winner_changed = false`**.
- **Qualitative gallery check (`08_aos_oof_distillation_gallery.png`):** On `O5` and empty forest `F8`, `Arm 6 (Web Feat Ctrl)` fires large sunlit warm-clutter false activations, whereas `Arm 3 (SAT Feat KD)` cleanly suppresses them (`F8` final detections = `0`).

### 2.3 POP `dev200` Zero-Shot Transfer & Tier 2 Independent Synthetic Silhouettes
- **No real-world pixel-level human silhouettes exist** across `ForestPersonsIR`, `ForestPersons RGB`, or `AOS Zenodo 4024677`; Otsu pseudo-masks were **never** used as boundary ground truth. All boundary metrics below use **Tier 2 independent synthetic `MR-29` articulated silhouettes (`n = 15` non-empty scenes)**.
- **POP `dev200` zero-shot (`a64`):** `Arm 3` (`R50 = 0.1956`, `FP50 = 2.115`) avoids the collapse seen in `Arm 1/2` (`0.1218 / 0.1273`; `Arm 3 − Arm 1 ΔR50 = +0.0638, p_holm = 0.0020`) and cuts `FP50` vs `Arm 6 Web Ctrl` (`−0.760, p_holm = 0.0020`). However, no model meets the `0.425` FP budget zero-shot on `POP dev200`, consistent with Stage 11.9.
- **Tier 2 synthetic boundary fidelity:** `Arm 1` (`vis_BIoU = 0.2316, BF1@2px = 0.6376`) and `Arm 2` (`0.2479, 0.6976`) retain the highest synthetic contour alignment. `SAT`-teacher arms trade synthetic contour tightness for real-world box localization (`Arm 3 vis_BIoU = 0.1462`, `Arm 3 − Arm 0 = −0.0513, p_holm = 0.0016`; `Arm 5 = 0.1838`, NS vs `Arm 0`).

### 2.4 Teacher–Student OOF Feature Alignment (`P_glv_N32_R35_mm`, Held-Out `O6`)
Measured against each arm's **actual** teacher reference (`training_and_feature_alignment.csv`, verified corrected for `Arm 6` vs `vitl_web`):
- `Arm 3` vs `vitl_sat`: `F4 = 0.8158, F8 = 0.8650, F16 = 0.7636, F32 = 0.6016`.
- `Arm 6` vs `vitl_web`: `F4 = 0.7929, F8 = 0.8848, F16 = 0.6870, F32 = 0.6174`.
- `Arm 4` (contrastive-only) vs `vitl_sat`: `F4 = 0.6059, F8 = 0.5660, F16 = 0.3317, F32 = 0.0825`.
- `Arm 7` (`SAT→SAT`) vs `vitl_sat`: `F4 = 0.8286, F8 = 0.8895, F16 = 0.7673, F32 = 0.6061`.

### 2.5 3-Seed Stability Repeat (`O6`, Seeds `20261210–20261212`)
Evaluated on `O6` at each arm's locked `O6 cal_thr` (`0.988569` for `Arm 4`, `0.999630` for `Arm 6`) using `evaluate_sar_detection_suite`:
- **`arm4_sat_ctr_kd`:** `IR F1@50 = 0.8362 ± 0.0295 (CV 3.52%)` | `O6 R25 = 0.8788 ± 0.0694` | `O6 AP50 = 0.3173 ± 0.2271` (range `0.0569–0.4735`).
- **`arm6_web_feat_ctrl`:** `IR F1@50 = 0.8307 ± 0.0409 (CV 4.92%)` | `O6 R25 = 0.8333 ± 0.1388` | `O6 AP50 = 0.0871 ± 0.0418` (range `0.0620–0.1353`).
Note: `Arm 4` achieved a higher mean `O6 AP50` than `Arm 6`, but seed `20261211` dipped sharply (`0.0569`), emphasizing the importance of multi-seed variance reporting.

---

## 3. Verification and Post-Run Audit Notes

Two post-run evaluation bugs discovered during visual inspection of Figures 06 and 07 were fixed cleanly from saved checkpoints (zero retraining required) and patched in `scripts/run_stage11_12d_sat_cross_modal_distill.py`:
1. `arm6_web_feat_ctrl` feature alignment in `training_and_feature_alignment.csv` and Fig 06 was initially compared against `vits_web` instead of its true teacher `vitl_web`; recomputed cleanly against `vitl_web`.
2. `multiseed_stability_fold_o6.csv` and Fig 07 initially passed single-scene `o6_vps` to full 6-scene LOSO calibration, yielding `0.0`; recomputed at each arm's locked `O6 cal_thr` and verified exact 5-decimal parity on seed `20261210`.

---

## 4. Deliverables

- Code & Config: `src/forestpersons/segmentation/sat_cross_modal_distillation.py`, `scripts/run_stage11_12d_sat_cross_modal_distill.py`, `configs/publication/stage_11_12d_sat_cross_modal_distill.json`, `tests/test_stage11_12d_sat_cross_modal_distill.py`.
- Exports (`docs/publication/stage_11_12d/`): `10` CSVs (`architecture_and_projection_audit.csv`, `training_and_feature_alignment.csv`, `ir_val600_distillation_arms.csv`, `ir_body_fragmentation_and_fp_taxonomy.csv`, `aos_40vp_strict_oof_loso.csv`, `aos_40vp_per_scene_and_empty_clutter.csv`, `pop_dev200_zeroshot_transfer.csv`, `tier2_synthetic_boundary_evaluation.csv`, `multiseed_stability_fold_o6.csv`, `paired_bootstrap_holm_ci.csv`) + `stage_11_12d_summary.json`.
- Cumulative workbook: `LogXY_Publication_Benchmark_Stage11_12D.xlsx` (`121` sheets, `10` new `S11_12D_*` tabs).
- Figures (all `8` visually inspected): `01_architecture_diagram_stage11_12d.png` through `08_aos_oof_distillation_gallery.png`.

**Decision:** Keep `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` as the frozen primary SAR winner (`frozen_winner_changed = false`). Record `Arm 3 (SAT→ViT-S FG-aware Feat+Sem KD)` as a **major high-localization zero-overhead distillation finding** (`AOS AP50 = 0.6111`, `empty_FP = 0.0000`, `IR R50 = 0.9617`, `frag = 8`) for consolidated evaluation in **Stage 11.12E** once approved. **Stopped awaiting explicit researcher approval before Stage 11.12E.**
