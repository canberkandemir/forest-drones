# Stage 11.7 — Contrastive Distillation Loss (Thermal Teacher → AOS Student)

**Date:** December 23, 2026
**Stage:** `11.7` — Principal Supervisor Request (Test 2, Contrastive Loss Part)
**Status:** `COMPLETED_AWAITING_APPROVAL` (explicit approval required before **Stage 11.8 — Boundary Detection and Occlusion Analysis**)
**Online W&B Run:** [`7k5jra02`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/7k5jra02) (project `logxy`, group `publication_stage_11_7_contrastive_distillation`; monotonic step logging, zero step-reset warnings)
**Cumulative Workbook:** `LogXY_Publication_Benchmark_Stage11_7.xlsx` (`60` sheets, `SHA-256: 8616a8e1a278f4d66a9a9037953b84bb2b64d12dd153b32c1f0f0aab21e1d512`; all six prior workbooks preserved byte-identically)
**Runtime:** `7,353.65 s` (`2 h 02 m 34 s`) on local Apple M4 MPS (FP32, `256×320`, `15` new models trained; `13` Stage 11.6 controls reused SHA-256 verified)

> [!IMPORTANT]
> **Scope & Guardrail Verification:** Stage 11.7 compares collision-guarded spatial/patch-level InfoNCE distillation (**Arm 2**, **Arm 2b**) against reused Stage 11.6 controls (**Arm 0**, **Arm 1**, **Arm 1b**) under identical splits, frozen `ViT-S/16 Web` backbone (`4610ad75...`), `seed=20261210`, and `2,924,281` trainable decoder parameters. **Boundary silhouette ground truth (Stage 11.8), protected `TEST` splits (`ForestPersonsIR test1376`, `AOS F0–F7, F9, F11`), and manuscript writing were not started or accessed.** Do not interpret bounding-box AP50/AP75 changes as verified pixel-level silhouette boundary accuracy prior to Stage 11.8.

---

## 1. Executive Summary & Honest Verdict

**Headline answer to the Stage 11.7 scientific questions:**
1. **Does contrastive KD outperform non-contrastive KD (`Arm 1` / `Arm 1b`)?**
   - **On `strict_oof_loso` Real AOS (independent `cal_hpo_0.425` operating points):** **Yes in point estimates, especially on localization and single/integral views — but NOT statistically significant on `MR-25 R25`.** `Arm 2` (`Contrastive KD τ=0.10`) achieved the highest `strict_oof_loso` scores across all three representations:
     - **Canonical `MR-25 (N16, R5.5)`:** `FROC25 = 0.9792` (`+3.65 pp` vs `Arm 1` `0.9427`, `+6.77 pp` vs `Arm 1b` `0.9115`), **`OOF R25 = 0.9792`** (`+1.56 pp` vs `Arm 1`, `vp p=0.224, scene p=0.457`), **`AP50 = 0.2571` (`2.36×` `Arm 1`'s `0.1088`!)**, `FP25 = 0.4667` (`−0.067` vs `Arm 1`, `−0.100` vs `Arm 1b`), and `empty_FP = 0.0500`.
     - **Single-view `A`:** `FROC25 = 0.8438` (`+16.15 pp` vs `Arm 1` `0.6823`), `OOF R25 = 0.7760` (`+18.22 pp` vs `Arm 1` `0.5938`), **`AP50 = 0.2804` (`2.12×` `Arm 1`!)**.
     - **Integral `C2_N96`:** `FROC25 = 0.9271` (`+14.06 pp` vs `Arm 1` `0.7865`), `OOF R25 = 0.8438` (`+6.25 pp`, `vp p=0.100, scene p=0.162`), **`FP25 = 0.3000` (inside `0.425` budget!)**, **`AP50 = 0.2737`**.
   - **CRITICAL CONFOUND REVEALED by `matched_a64_oof_loso` (`mask=0.30, area=64, p90, thr=0.99`):** When every arm uses the **exact same operating rule**, **`Arm 0` (no KD) jumps from `0.6875 / 0.8750 / 0.6000 / 0.1333` all the way to `FROC25=0.9844, R25=0.9792, FP25=0.2667, empty_FP=0.0000`!** That proves **most of Stage 11.6's apparent `strict_oof_loso` recall gap between `Arm 0` and KD came from `IR cal100` selecting `min_area=24, mean, thr=0.70` for `Arm 0`**, rather than weaker learned representations. Under matched `a64`, **`Arm 2` no longer leads `MR-25 R25` (`0.9219` vs `Arm 0` `0.9792`, `Arm 1` `0.9583`)**, **yet still achieves the highest AOS `AP50` across all three families (`Single_A: 0.2874`, `C2_N96: 0.3259`, `MR-25: 0.2583` vs `Arm 1` `0.1236`).**
2. **Did contrastive KD reduce the AOS `LOSO FP25` overshoot (`0.5333 / 0.5667 → ≤ 0.425`) or empty-forest clutter?**
   - **Partially.** Under `strict_oof_loso`, `Arm 2` and `Arm 2b` trimmed `MR-25 FP25` from `0.5333/0.5667` to **`0.4667`** (still `0.042` above `0.425`, driven by `O1=0.60, O3=0.60, O5=0.60, O6=1.00`), while cutting `C2_N96 FP25` from `0.4667 → 0.3000`. Under `matched_a64_oof_loso`, `Arm 0` (`0.2667`), `Arm 1` (`0.3000`), and `Arm 2` (`0.3000`) all cleared `0.425`. Raw empty-forest clutter (`thr=0.30, area≥64`) dropped relative to `Arm 0` (`F8/F10: 9.2/10.2 → 6.8/6.6` for `Arm 2`), beating `Arm 1` (`7.2/7.0`) slightly, though `Arm 1b` (`5.8/5.4`) stayed lowest.
3. **Did contrastive KD resolve the in-domain `IR val600` recall drop (`−2.0` to `−2.3 pp` in Stage 11.6)?**
   - **No (honest negative finding).** Under matched `a64`, both `Arm 2` (`AP=0.5547, AP75=0.6523, R50=0.9133, FP50=0.2650, F1=0.8386`) and `Arm 2b` (`AP=0.5661, AP75=0.6753, R50=0.9167, FP50=0.3367, F1=0.8136`) **degraded IR `val600` further** than `Arm 1` (`AP=0.5962, R50=0.9233`) and `Arm 0` (`AP=0.6580, R50=0.9467, p=0.000`).
4. **Did combining Feature + Contrastive KD (`Arm 2b`) help?**
   - **No — negative interaction.** `Arm 2b` was worse than `Arm 2` on AOS `strict_oof_loso` (`MR-25 R25: 0.9427 vs 0.9792, vp p=0.003, scene p=0.181`; `C2_N96 R25: 0.7656 vs 0.8438, vp p=0.048`) and worse than `Arm 1` on IR `a64 FP50` (`0.3367 vs 0.2633, p=0.000`) and `F1_50` (`0.8136 vs 0.8445, p=0.002`). Pulling positives to `0.90` while pushing negatives apart left a higher negative floor (`0.336` vs `0.075` in `Arm 2`).
5. **Did the FN-collision guard matter?**
   - **Yes (clear ablation evidence on fold `O6`).** Removing the spatial-neighbor + teacher-cosine FN guard (`diag_noguard`) crashed unseen `F8` cosine alignment (`0.576 → 0.451`), `F32` cosine (`0.497 → 0.355`), and `O6 MR-25 a64 R25` (`0.8636 → 0.8182`), while increasing empty-forest raw clutter (`6.7 → 8.2` comps/img).

---

## 2. Protocol, Checkpoints & Exact Stage 11.6 Parity

Full specification frozen prior to execution in [`stage_11_7_spec_freeze.md`](stage_11_7_spec_freeze.md) and [`stage_11_7_contrastive_distillation.json`](../../configs/publication/stage_11_7_contrastive_distillation.json).

- **Reused Stage 11.6 controls (all `13/13` SHA-256 verified, NOT retrained):** `arm0_nodistill` (`1`), `arm1_feat_kd` (`6` folds), `arm1b_feat_prob_kd` (`6` folds).
- **Exact parity check:** `online_vs_cached_max_abs_diff = 0.0`, **`stage11_6_ir_parity_max_diff = 0.00000`** across all `Arm 0/1/1b` IR `matched_a64` metrics.
- **New models trained (`15` total, [`checkpoint_inventory.csv`](stage_11_7/checkpoint_inventory.csv)):** `arm2_contrastive_kd` (`O1..O6`, `352.8–433.8 s/fold`), `arm2b_feat_contrastive_kd` (`O1..O6`, `235.8–261.3 s/fold`), and `3` exploratory `fold O6` ablations (`diag_tau007`, `diag_tau020`, `diag_noguard`, `214.8–220.4 s/fold`).
- **Training convergence (epoch 10, [`training_history.csv`](stage_11_7/training_history.csv)):**

| Arm | Folds | `seg_loss` | `ctr_loss` | `pos_sim` | `neg_sim` | Margin (`pos−neg`) | `cal_pseudo_dice` |
|---|---|---:|---:|---:|---:|---:|---:|
| `arm2_contrastive_kd` | `6` | `0.1955–0.2036` | `1.749–1.835` | `0.625–0.635` | **`0.073–0.079`** | **`0.552–0.559`** | `0.8589–0.8734` |
| `arm2b_feat_contrastive_kd` | `6` | `0.1978–0.2006` | `2.135–2.204` | **`0.897–0.900`** | `0.330–0.346` | `0.551–0.568` | `0.8595–0.8738` |
| `diag_tau007` | `O6` | `0.1993` | `1.119` | `0.638` | `0.104` | `0.534` | `0.8609` |
| `diag_tau020` | `O6` | `0.1959` | `3.300` | `0.628` | `0.040` | `0.588` | `0.8625` |
| `diag_noguard` | `O6` | `0.1981` | `3.035` | `0.568` | `0.108` | `0.460` | `0.8654` |

- **Portable HPC template:** [`stage_11_7_cuda_cluster_template.sh`](../../configs/publication/stage_11_7_cuda_cluster_template.sh) (zero personal paths).

---

## 3. Out-of-Fold Feature Alignment (`O1..O6`, `P_glv_N32_R35_mm`)

Source: [`feature_alignment_oof.csv`](stage_11_7/feature_alignment_oof.csv):

| Arm | `F4` cos / RMSE | `F8` cos / RMSE | `F16` cos / RMSE | `F32` cos / RMSE |
|---|---:|---:|---:|---:|
| `Arm 0` (No KD) | `0.7119 / 0.8410` | `0.7291 / 1.0027` | `0.5703 / 1.1057` | `0.6218 / 1.1532` |
| `Arm 1` (Feat KD) | `0.8905 / 0.5638` | `0.9728 / 0.5966` | **`0.7876 / 0.8756`** | `0.9161 / 0.7789` |
| `Arm 1b` (Feat+Prob KD) | **`0.8928 / 0.5634`** | **`0.9729 / 0.6004`** | `0.7875 / 0.8757` | **`0.9187 / 0.7860`** |
| `Arm 2` (Contrastive KD) | `0.6749 / 0.7621` | `0.5873 / 0.8527` | `0.4874 / 0.9530` | `0.4686 / 1.0013` |
| `Arm 2b` (Feat+Ctr KD) | `0.8767 / 0.5733` | `0.9219 / 0.6105` | `0.7111 / 0.8865` | `0.8670 / 0.8009` |

`Arm 2` intentionally trades lower absolute cosine similarity to the teacher for a **clean discriminative margin** (`pos−neg ≈ 0.55`, pushing negatives down to `0.075`), which also lowers RMSE relative to `Arm 0` (`F8: 1.003→0.853`, `F32: 1.153→1.001`).

---

## 4. In-Domain `ForestPersonsIR val600` (`matched area=64, p90, thr=0.99`)

Source: [`ir_val600_comparison.csv`](stage_11_7/ir_val600_comparison.csv) (`cal_hpo_0.425` rows also archived in CSV; `test1376` locked):

| Arm | `AP` | `AP25` | `AP50` | `AP75` | `R25` | `R50` | `R75` | `FP50/img` | `F1_50` | `R20` | `ctr_err50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Arm 0` (No KD) | **`0.6580`** | **`0.9737`** | **`0.9071`** | **`0.7797`** | **`0.9900`** | **`0.9467`** | **`0.8683`** | `0.3383` | `0.8286` | **`0.9765`** | `1.77 px` |
| `Arm 1` (Feat KD) | `0.5962` | `0.9334` | `0.8718` | `0.7169` | `0.9733` | `0.9233` | `0.8300` | `0.2633` | `0.8445` | `0.9577` | **`1.59 px`** |
| `Arm 1b` (F+P KD) | `0.6057` | `0.9398` | `0.8795` | `0.7279` | `0.9733` | `0.9267` | `0.8250` | **`0.2367`** | **`0.8567`** | `0.9577` | `1.73 px` |
| `Arm 2` (Ctr KD) | `0.5547` | `0.9273` | `0.8169` | `0.6523` | `0.9800` | `0.9133` | `0.7950` | `0.2650` | `0.8386` | `0.9484` | `1.93 px` |
| `Arm 2b` (F+Ctr) | `0.5661` | `0.9358` | `0.8254` | `0.6753` | `0.9800` | `0.9167` | `0.8167` | `0.3367` | `0.8136` | `0.9531` | `1.83 px` |

---

## 5. Out-of-Fold Real AOS Evaluation (`Zenodo 4024677`, `pos30` + unseen `F8/F10`)

Sources: [`aos_oof_families.csv`](stage_11_7/aos_oof_families.csv), [`aos_summary.csv`](stage_11_7/aos_summary.csv), [`aos_oof_per_scene.csv`](stage_11_7/aos_oof_per_scene.csv), [`empty_forest_vegetation_fp.csv`](stage_11_7/empty_forest_vegetation_fp.csv).

### 5.1 Primary `strict_oof_loso` (Per-Arm `IR cal100` HPO Operating Points)

| Family | Arm | `OOF FROC25` | `OOF AP25` | `OOF AP50` | `OOF R25` | `OOF FP25/img` | `OOF empty_FP` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Single_A` | `Arm 0` | `0.4896` | `0.8379` | `0.1876` | `0.4115` | `0.3667` | `0.6000` |
| `Single_A` | `Arm 1` | `0.6823` | `0.8253` | `0.1323` | `0.5938` | `0.3667` | **`0.3667`** |
| `Single_A` | `Arm 1b` | `0.5521` | `0.8381` | `0.1250` | `0.5573` | `0.4333` | `0.4000` |
| `Single_A` | **`Arm 2` (Ctr)** | **`0.8438`** | **`0.8654`** | **`0.2804`** | **`0.7760`** | **`0.3667`** | `0.5833` |
| `Single_A` | `Arm 2b` (F+Ctr) | `0.6250` | `0.8298` | `0.2238` | `0.6979` | `0.5333` | `0.5000` |
| `Integral_C2_N96` | `Arm 0` | `0.5677` | `0.8567` | `0.2380` | `0.6094` | `0.4667` | `0.4000` |
| `Integral_C2_N96` | `Arm 1` | `0.7865` | `0.8914` | `0.1546` | `0.7812` | `0.4667` | `0.5000` |
| `Integral_C2_N96` | `Arm 1b` | `0.7969` | `0.8868` | `0.1694` | `0.7865` | `0.4667` | **`0.3833`** |
| `Integral_C2_N96` | **`Arm 2` (Ctr)** | **`0.9271`** | **`0.9196`** | **`0.2737`** | **`0.8438`** | **`0.3000`** | `0.7500` |
| `Integral_C2_N96` | `Arm 2b` (F+Ctr) | `0.7812` | `0.8738` | `0.2153` | `0.7656` | `0.5000` | `0.5167` |
| `Canonical MR-25` | `Arm 0` | `0.6875` | `0.9477` | `0.1645` | `0.8750` | `0.6000` | `0.1333` |
| `Canonical MR-25` | `Arm 1` | `0.9427` | `0.9646` | `0.1088` | `0.9635` | `0.5333` | `0.0667` |
| `Canonical MR-25` | `Arm 1b` | `0.9115` | **`0.9731`** | `0.1368` | `0.9740` | `0.5667` | **`0.0333`** |
| `Canonical MR-25` | **`Arm 2` (Ctr)** | **`0.9792`** | `0.9688` | **`0.2571`** | **`0.9792`** | **`0.4667`** | `0.0500` |
| `Canonical MR-25` | `Arm 2b` (F+Ctr) | `0.9115` | `0.9512` | `0.2178` | `0.9427` | **`0.4667`** | `0.0500` |

### 5.2 Key Confound-Isolation Diagnostic: `matched_a64_oof_loso` (`mask=0.30, area=64, p90, thr=0.99`)

| Arm (`Canonical MR-25`, `a64`) | `OOF FROC25` | `OOF AP25` | `OOF AP50` | `OOF R25` | `OOF FP25/img` | `OOF empty_FP` |
|---|---:|---:|---:|---:|---:|---:|
| **`Arm 0` (No KD)** | **`0.9844`** | `0.9791` | `0.2228` | **`0.9792`** | **`0.2667`** | **`0.0000`** |
| `Arm 1` (Feat KD) | `0.9688` | **`0.9824`** | `0.1236` | `0.9583` | `0.3000` | `0.0167` |
| `Arm 1b` (F+P KD) | `0.9635` | `0.9706` | `0.1525` | `0.9635` | `0.4667` | `0.0500` |
| `Arm 2` (Ctr KD) | `0.9583` | `0.9727` | **`0.2583`** | `0.9219` | `0.3000` | `0.0833` |
| `Arm 2b` (F+Ctr KD) | `0.9583` | `0.9618` | `0.2523` | `0.9583` | `0.4667` | `0.0500` |

- **Per-scene `Arm 2` (`strict_oof_loso`, `MR-25`):** `O1: R25=1.00, FP=0.60` (down from `1.60` Arm 0 / `1.20` Arm 1!); `O2: 0.96, 0.00`; `O3: 1.00, 0.60`; `O4: 1.00, 0.00`; `O5: 0.95, 0.60`; `O6: 0.9545, 1.00`.
- **Unseen empty-forest raw clutter (`thr=0.30, area≥64`, comps/img):** `Arm 0: 9.2/10.2`, `Arm 1: 7.2/7.0`, **`Arm 1b: 5.8/5.4`**, `Arm 2: 6.8/6.6`, `Arm 2b: 7.6/6.6`.
- **Preserved 40-vp references (separate protocol rows in [`aos_summary.csv`](stage_11_7/aos_summary.csv)):** `ViT-S Web (16C.7)`: `0.9948 / 0.9837 / 0.3143 / 0.9750 / 0.3333 / 0.0000`; `ConvNeXt-Tiny (11.5)`: `0.9896 / 0.9550 / 0.5000`; `ViT-L SAT-493M (11.2)`: `0.9688 / 0.9250 / 0.4667`; `DINOvTree-B QT (11.4)`: `0.9635 / 0.9355 / 0.5000`; `Thermal YOLO11s`: `0.4063 / 0.3777 / 0.5667`.

---

## 6. Exploratory Fold-`O6` Temperature & FN-Guard Ablation

Source: [`o6_temperature_fn_guard_ablation.csv`](stage_11_7/o6_temperature_fn_guard_ablation.csv) (strictly post-hoc diagnostic, not used to retune primary arms):

| Setting (`fold O6`) | `IR a64 AP` | `IR a64 R50` | `IR a64 FP50` | `OOF F8 cos` | `OOF F32 cos` | `O6 MR-25 a64 R25` | `F8/F10` clutter mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `τ=0.07 (guard)` | `0.5696` | `0.9067` | **`0.2167`** | **`0.5798`** | **`0.5226`** | **`0.9545`** | **`5.5`** |
| `τ=0.10 (Arm 2)` | `0.5547` | `0.9133` | `0.2650` | `0.5760` | `0.4974` | `0.8636` | `6.7` |
| `τ=0.20 (guard)` | `0.5206` | `0.8933` | `0.3367` | `0.5758` | `0.4761` | `0.9091` | `6.9` |
| `τ=0.10 (no guard)` | **`0.5797`** | **`0.9333`** | `0.3117` | `0.4508` | `0.3553` | `0.8182` | `8.2` |

---

## 7. Paired Bootstrap Statistical Tests (`B = 2,000`)

Source: [`paired_bootstrap_ci.csv`](stage_11_7/paired_bootstrap_ci.csv) (selected key contrasts):

| Contrast | Dataset | Unit | Metric | Δ (B − A) | 95% CI | `p` (2-sided) |
|---|---|---|---|---:|---|---:|
| `Arm 2 − Arm 0` | `IR_val600_matched_a64` | `image_600` | `R50` | `−0.0333` | `[−0.0483, −0.0200]` | **`0.000`** |
| `Arm 2 − Arm 0` | `IR_val600_matched_a64` | `image_600` | `FP50/img` | **`−0.0733`** | `[−0.1183, −0.0300]` | **`0.001`** |
| `Arm 2 − Arm 0` | `AOS_OOF_MR25` | `scene_6` | `R25` | **`+0.1042`** | `[+0.0286, +0.1749]` | **`0.002`** |
| `Arm 2 − Arm 0` | `AOS_OOF_Integral_C2` | `scene_6` | `R25` | **`+0.2344`** | `[+0.1597, +0.3056]` | **`0.000`** |
| `Arm 2 − Arm 1` | `IR_val600_matched_a64` | `image_600` | `R50` | `−0.0100` | `[−0.0250, +0.0050]` | `0.232` |
| `Arm 2 − Arm 1` | `AOS_OOF_MR25` | `vp_30` / `scene_6` | `R25` | `+0.0156` | `[−0.0093, +0.0637]` | `0.224 / 0.457` |
| `Arm 2 − Arm 1` | `AOS_OOF_Integral_C2` | `vp_30` / `scene_6` | `R25` | `+0.0625` | `[−0.0099, +0.1468]` | `0.100 / 0.162` |
| `Arm 2 − Arm 1b` | `AOS_OOF_MR25` | `vp_30` / `scene_6` | `R25` | `+0.0052` | `[−0.0181, +0.0247]` | `0.900 / 0.862` |
| `Arm 2b − Arm 1` | `IR_val600_matched_a64` | `image_600` | `FP50/img` | **`+0.0733`** | `[+0.0383, +0.1117]` | **`0.000`** |
| `Arm 2b − Arm 2` | `AOS_OOF_MR25` | `vp_30` / `scene_6` | `R25` | `−0.0365` | `[−0.0769, +0.0000]` | `0.003 / 0.181` |

---

## 8. Deliverables, Preserved Integrity & Honest Limitations

- **Code & Configs:** `src/forestpersons/segmentation/contrastive_distillation.py`, `scripts/run_stage11_7_contrastive_distillation.py`, `configs/publication/stage_11_7_contrastive_distillation.json`, `configs/publication/stage_11_7_cuda_cluster_template.sh`, `tests/test_stage11_7_contrastive_distillation.py`.
- **Sanitized Exports (`docs/publication/stage_11_7/`):** `11` Unix-LF CSVs + [`stage_11_7_summary.json`](stage_11_7/stage_11_7_summary.json).
- **Local Figures (`outputs/stage11_7_contrastive_distillation/figures/`, all 8 visually verified outside Git):** `01_contrastive_kd_architecture_and_fn_guard.png` through `08_probmap_gallery_and_failure_cases.png` (Fig 6 y-axis fixed post-export to `[0.35, 0.70]` so `0.451` no longer clips).
- **Preserved Workbook SHA-256 Digests (all 6 byte-identical):** `116-sheet: 0d78e120...`, `Stage 11.2: 8d1543c8...`, `Stage 11.3: e1de0e68...`, `Stage 11.4: a23421c9...`, `Stage 11.5: 2bc6cadc...`, `Stage 11.6: e161d9c8...`.
- **New Stage 11.7 Workbook (60 sheets):** `LogXY_Publication_Benchmark_Stage11_7.xlsx` (`SHA-256: 8616a8e1a278f4d66a9a9037953b84bb2b64d12dd153b32c1f0f0aab21e1d512`).
- **Key limitations:** (1) Single-seed (`20261210`) pilot; multi-seed variance is deferred to Stage 11.9. (2) Operating-point sensitivity dominates `strict_oof_loso` comparisons (`Arm 0` under `matched_a64` achieved `0.9844 / 0.9792 / 0.2667 / 0.0000`, proving any publication claim about KD must report **both** independent `cal100` HPO and fixed `a64/p90` protocols!). (3) `diag_tau007` outperformed `τ=0.10` on empty clutter and `O6 a64 R25`, but was strictly post-hoc on 1 fold. (4) Transient OTel metrics export timeouts hit stdout during W&B syncing, though all 5 files, 6 media, and 12 artifacts synced cleanly to [`7k5jra02`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/7k5jra02).

---

## 9. Recommendation for Next Step (Stage 11.8)

**Stopped awaiting explicit approval.** For **Stage 11.8 — Boundary Detection and Occlusion Analysis**, do **not** start additional distillation sweeps on `O1..O6`. Instead, evaluate the **non-circular boundary hypothesis** raised by Dr. Davide Baroli using saved FP32 probability maps from `ViT-S Web (16C.7)`, `ViT-L SAT-493M (11.2)`, `ConvNeXt-Tiny (11.5)`, `Arm 1` (`11.6`), and `Arm 2` (`11.7`, which notably raised AOS `AP50` `0.124→0.258` under matched `a64`!) against **independent synthetic ground-truth silhouettes and/or non-Otsu human-annotated boundary checks** — never Otsu thermal pseudo-masks.
