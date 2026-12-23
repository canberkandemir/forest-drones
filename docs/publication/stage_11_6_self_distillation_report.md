# Stage 11.6 — Cross-Representation Teacher–Student Self-Distillation (Thermal Teacher → AOS Student)

**Date:** December 23, 2026
**Stage:** `11.6` — Principal Supervisor Request (Test 2, Non-Contrastive Part)
**Status:** `COMPLETED_AWAITING_APPROVAL` (explicit approval required before **Stage 11.7 — Contrastive Distillation Loss**)
**Online W&B Run:** [`b1sihjtp`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/b1sihjtp) (project `logxy`, group `publication_stage_11_6_self_distillation`)
**Cumulative Workbook:** `LogXY_Publication_Benchmark_Stage11_6.xlsx` (`49` sheets, `SHA-256: e161d9c8ddb6acdac56911e70ec967ff9bb55b809bb1261dac2407b0d83a9b24`; all five prior workbooks preserved byte-identically)
**Runtime:** `3,652.23 s` (`1 h 01 m 14 s`) on local Apple M4 MPS (FP32, `256×320`, `13` models trained end-to-end)

> [!IMPORTANT]
> **Scope & Guardrail Verification:** Stage 11.6 executed strictly **non-contrastive cross-representation** self-distillation (`R0_single_view` thermal teacher → pixel-aligned MR-18C AOS thermal integral student, `0.0 px` alignment error). Contrastive distillation (InfoNCE / CRD), Stage 11.8 silhouette boundary ground-truth evaluation, manuscript writing, and all protected `TEST` splits (`ForestPersonsIR test1376`, `AOS F0–F7, F9, F11`) were **not** accessed or executed.

---

## 1. Executive Summary

We implemented and evaluated the first controlled **zero-leakage 6-fold scene-disjoint LOSO** distillation pipeline for through-foliage aerial person detection, matching a freshly trained non-distilled control (**Arm 0**) against two non-contrastive student configurations (**Arm 1:** multi-scale FAPM cosine + channel-standardized L2 feature KD; **Arm 1b:** Arm 1 + soft-probability BCE self-distillation) under identical frozen `DINOv3 ViT-S/16 Web` backbones (`21,596,544` frozen, `2,924,281` trainable parameters), FP32 precision, optimizer schedule, and random seed (`20261210`).

**Headline Verified Findings (`B = 2,000` paired bootstrap):**
1. **Large out-of-fold feature-alignment gains on strictly unseen scenes (`O1..O6`, `P_glv_N32_R35_mm`):** Multi-scale cosine similarity vs. the frozen single-view teacher jumped from `0.5703–0.7291` (`Arm 0`) to **`0.7876–0.9728` (`Arm 1`)** and **`0.7875–0.9729` (`Arm 1b`)**, with standardized L2 RMSE dropping across every scale (`F4: 0.841→0.564`, `F8: 1.003→0.597`, `F16: 1.106→0.876`, `F32: 1.153→0.779`).
2. **Strong out-of-fold AOS gains over the matched non-distilled control (`Arm 0`):**
   - **Canonical `MR-25 (N16, R5.5)`:** `Arm 1` lifted `OOF R25` **`0.8750 → 0.9635 (+8.85 pp; vp p=0.001, scene p=0.030)`** and `OOF FROC25` **`0.6875 → 0.9427 (+25.52 pp)`**, cutting `empty_FP` **`0.1333 → 0.0667`**. `Arm 1b` reached **`OOF R25 = 0.9740 (+9.90 pp; vp p=0.000, scene p=0.002)`**, `AP25 = 0.9731`, `OOF FROC25 = 0.9115`, and `empty_FP = 0.0333`.
   - **Integral `C2_N96`:** `OOF R25` surged **`0.6094 → 0.7812 (+17.19 pp, p=0.000)`** (`Arm 1`) and **`0.7865 (+17.71 pp, p=0.000)`** (`Arm 1b`); `OOF FROC25` rose `0.5677 → 0.7865 / 0.7969`.
   - **Single-view `A`:** `OOF R25` climbed `0.4115 → 0.5938` (`Arm 1`, `empty_FP 0.6000→0.3667`) / `0.5573` (`Arm 1b`).
   - **Unseen empty-forest raw clutter (`thr=0.30, area≥64`):** `F8: 9.2 → 7.2 → 5.8`, `F10: 10.2 → 7.0 → 5.4` components/image (nearly halved).
3. **Clear in-domain IR trade-off (honest negative finding on `ForestPersonsIR val600`):** Under matched `area=64, p90, thr=0.99`, both KD arms **traded ~2.0–2.3 pp in-domain recall and AP** (`R50: 0.9467 → 0.9233/0.9267, p=0.000`; `AP: 0.6580 → 0.5962/0.6057`; `AP75: 0.7797 → 0.7169/0.7279`) for **lower false positives** (`FP50: 0.3383 → 0.2633/0.2367, p=0.000`; `F1_50: 0.8286 → 0.8445/0.8567`).
4. **Critical comparison to the preserved `16C.7` teacher:** Freshly trained `Arm 0` underperformed the preserved `16C.7` reference (`FROC25=0.9948, LOSO R25=0.9750, FP25=0.3333, empty_FP=0.0000`). Distillation **dramatically closed the gap back to `16C.7` (`0.9740` vs. `0.9750` `LOSO R25`)** relative to the matched fresh control `Arm 0`, but **did not surpass `16C.7`'s preserved `FROC25=0.9948`, `AP50=0.3143`, `FP25=0.3333`, or `empty_FP=0.0000`**.

---

## 2. Scientific Protocol & Specification Freeze

Full specification frozen prior to execution in [`stage_11_6_spec_freeze.md`](stage_11_6_spec_freeze.md) and [`stage_11_6_self_distillation.json`](../../configs/publication/stage_11_6_self_distillation.json).

- **Distillation taxonomy (terminology discipline):** Stage 11.6 performs **cross-representation** distillation within LWIR thermal imagery (`R0_single_view` sharp thermal teacher → `10` pixel-aligned MR-18C AOS thermal integral student views, **`0.0 px` geometric residual**). It is **not** true RGB↔Thermal cross-modal distillation (which exhibits `2–4 px` residual shift on `Zenodo 6382373` and `4024677`).
- **Zero-leakage 6-fold scene-disjoint LOSO (`O1..O6`):**
  - Distillation modes (`10` per viewpoint): `U_glv_N16_R35_mm`, `U_glv_N32_R20_mm`, `U_glv_N32_R35_mm`, `U_glv_N32_R55_mm`, `U_glv_N64_R35_mm`, `U_glv_N96_R55_mm`, `P_glv_N16_R35_mm`, `P_glv_N32_R35_mm`, `P_glv_N64_R35_mm`, `P_glv_N96_R55_mm`.
  - For held-out scene $s \in \{\text{O1..O6}\}$, the unlabeled distillation pool contains **only** $\text{O}\setminus\{s\}$ (`25` viewpoints × `10` modes = **`250` pairs**). Held-out $s$, empty forests `F8, F10`, and all protected `TEST` scenes `F0–F7, F9, F11` are hard-excluded (`verify_fold_disjointness`). Zero AOS ground-truth labels enter training.
- **Frozen teacher vs. trainable student:**
  - Teacher $T$: `facebook/dinov3-vits16-pretrain-lvd1689m` (`SHA-256: 4610ad75...`) + preserved Phase 16C.6/16C.7 checkpoint (`2fede9b9...`), `24,520,825` frozen parameters.
  - Student $S$ (`13` models): identical frozen `ViT-S/16` (`21,596,544` frozen) + fresh `DinoUNetInspired` (`2,924,281` trainable parameters). Exact FP32 cached backbone grids verified (`online_vs_cached_max_abs_diff = 0.0`); every trainable layer runs live forward/backward.
- **Training controls:** `seed = 20261210`, `10` epochs, `batch_size = 4`, `distill_batch_size = 4`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `grad_clip = 5.0`, FP32, `ForestPersonsIR train400` Otsu thermal pseudo-masks.
  - `arm0_nodistill` (`1` model): `L_seg` only (`λ_feat=0, λ_prob=0`).
  - `arm1_feat_kd` (`6` folds): `L_seg + 0.5 · mean_{k∈{4,8,16,32}}[(1 - cos(F_S, sg[F_T])) + MSE(F̂_S, sg[F̂_T])]`.
  - `arm1b_feat_prob_kd` (`6` folds): Arm 1 `+ 0.25 · BCE_logits(z_S, sg[σ(z_T)])`.
- **Portable HPC artifact:** [`stage_11_6_cuda_cluster_template.sh`](../../configs/publication/stage_11_6_cuda_cluster_template.sh) provides a SLURM/CUDA runner with zero machine-specific paths.

### Training Convergence & Checkpoints

All `13` checkpoints and hashes are logged in [`checkpoint_inventory.csv`](stage_11_6/checkpoint_inventory.csv) and epoch-by-epoch histories in [`training_history.csv`](stage_11_6/training_history.csv):

| Arm | Folds | Ep 10 `seg_loss` | Ep 10 `kd_loss` | Ep 10 `prob_loss` | Ep 10 `cal_pseudo_dice` | Train time / model |
|---|---|---:|---:|---:|---:|---:|
| `arm0_nodistill` | `all` (1) | `0.2068` | `0.0000` | `0.0000` | `0.8676` | `129.0 s` |
| `arm1_feat_kd` | `O1..O6` (6) | `0.1996–0.2020` | `0.1316–0.1393` | `0.0000` | `0.8472–0.8719` | `191.7–205.5 s` |
| `arm1b_feat_prob_kd` | `O1..O6` (6) | `0.2036–0.2064` | `0.1377–0.1455` | `0.0258–0.0298` | `0.8623–0.8700` | `230.1–359.3 s` |

---

## 3. Out-of-Fold Feature Alignment (`O1..O6`, `P_glv_N32_R35_mm`)

Source: [`feature_alignment_oof.csv`](stage_11_6/feature_alignment_oof.csv) / [`stage_11_6_summary.json`](stage_11_6/stage_11_6_summary.json) (evaluated strictly on held-out unseen scenes):

| Arm | `F4` cos / RMSE | `F8` cos / RMSE | `F16` cos / RMSE | `F32` cos / RMSE |
|---|---:|---:|---:|---:|
| `arm0_nodistill` | `0.7119 / 0.8410` | `0.7291 / 1.0027` | `0.5703 / 1.1057` | `0.6218 / 1.1532` |
| `arm1_feat_kd` | **`0.8905 / 0.5638`** | **`0.9728 / 0.5966`** | **`0.7876 / 0.8756`** | **`0.9161 / 0.7789`** |
| `arm1b_feat_prob_kd` | **`0.8928 / 0.5634`** | **`0.9729 / 0.6004`** | **`0.7875 / 0.8757`** | **`0.9187 / 0.7860`** |

Distillation aligns intermediate decoder features substantially on unseen scenes — strongest at `F8` (`+0.244` cosine) and `F32` (`+0.297` cosine) — while qualitative heatmaps (`06_feature_alignment_heatmaps.png`) confirm residual disagreement localizes primarily around warm non-person distractors (e.g., parked vehicles at the edge of `O2`) and heavily occluded patches.

---

## 4. In-Domain `ForestPersonsIR val600` Results

Source: [`ir_val600_comparison.csv`](stage_11_6/ir_val600_comparison.csv) (`O6` representative fold shown for KD arms; `test1376` locked):

| Arm | Regime | Params `(m, a, agg, thr)` | `AP` | `AP25` | `AP50` | `AP75` | `R25` | `R50` | `R75` | `FP50/img` | `F1_50` | `ctr_err50` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Arm 0` | `cal_hpo_0.425` | `0.3, 24, mean, 0.70` | `0.6710` | `0.9566` | `0.9040` | `0.7979` | `0.9900` | `0.9467` | `0.8683` | `0.9617` | `0.6510` | `1.77 px` |
| `Arm 1` | `cal_hpo_0.425` | `0.3, 64, mean, 0.85` | `0.6054` | `0.9381` | `0.8683` | `0.7275` | `0.9700` | `0.9233` | `0.8300` | `0.1867` | `0.8752` | `1.59 px` |
| `Arm 1b` | `cal_hpo_0.425` | `0.3, 48, mean, 0.85` | `0.6158` | `0.9484` | `0.8821` | `0.7407` | `0.9733` | `0.9267` | `0.8250` | `0.1850` | `0.8777` | `1.73 px` |
| `Arm 0` | `matched_a64_p90` | `0.3, 64, p90, 0.99` | **`0.6580`** | **`0.9737`** | **`0.9071`** | **`0.7797`** | **`0.9900`** | **`0.9467`** | **`0.8683`** | `0.3383` | `0.8286` | `1.77 px` |
| `Arm 1` | `matched_a64_p90` | `0.3, 64, p90, 0.99` | `0.5962` | `0.9334` | `0.8718` | `0.7169` | `0.9733` | `0.9233` | `0.8300` | `0.2633` | `0.8445` | `1.59 px` |
| `Arm 1b` | `matched_a64_p90` | `0.3, 64, p90, 0.99` | `0.6057` | `0.9398` | `0.8795` | `0.7279` | `0.9733` | `0.9267` | `0.8250` | **`0.2367`** | **`0.8567`** | `1.73 px` |

**Visibility / pose / sequence note** ([`ir_val600_visibility_pose_seq.csv`](stage_11_6/ir_val600_visibility_pose_seq.csv), `cal_hpo_0.425`): The ~2.0–2.3 pp IR `R50` dip concentrates in `seq 073` (`0.855 → 0.805/0.820`), `100%` visibility (`0.7959 → 0.7551`), and `standing` (`0.9295 → 0.9051/0.9079`), while `70%` visibility in `Arm 1b` matched `Arm 0` (`0.8286`). Under matched `a64`, `Arm 1` and `Arm 1b` cut `FP50` by **`−0.0750` (`p=0.000`)** and **`−0.1017` (`p=0.000`)**, lifting `F1_50` (`Arm 1b: +0.0281, p=0.007`).

---

## 5. Out-of-Fold Real AOS Evaluation (`Zenodo 4024677`)

### 5.1 Strictly Out-of-Fold Family Comparison (`pos30` vps + unseen `F8/F10`)

Source: [`aos_oof_families.csv`](stage_11_6/aos_oof_families.csv):

| Family | Arm | `OOF FROC25` | `OOF AP25` | `OOF AP50` | `OOF R25` | `OOF FP25/img` | `OOF empty_FP` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Single_A` | `Arm 0` | `0.4896` | `0.8379` | `0.1876` | `0.4115` | `0.3667` | `0.6000` |
| `Single_A` | `Arm 1` | **`0.6823`** | `0.8253` | `0.1323` | **`0.5938`** | **`0.3667`** | **`0.3667`** |
| `Single_A` | `Arm 1b` | `0.5521` | `0.8381` | `0.1250` | `0.5573` | `0.4333` | `0.4000` |
| `Integral_C2_N96` | `Arm 0` | `0.5677` | `0.8567` | `0.2380` | `0.6094` | `0.4667` | `0.4000` |
| `Integral_C2_N96` | `Arm 1` | `0.7865` | **`0.8914`** | `0.1546` | `0.7812` | `0.4667` | `0.5000` |
| `Integral_C2_N96` | `Arm 1b` | **`0.7969`** | `0.8868` | `0.1694` | **`0.7865`** | `0.4667` | **`0.3833`** |
| `Canonical_F_N16_R55` | `Arm 0` | `0.6875` | `0.9477` | `0.1645` | `0.8750` | `0.6000` | `0.1333` |
| `Canonical_F_N16_R55` | `Arm 1` | **`0.9427`** | `0.9646` | `0.1088` | `0.9635` | **`0.5333`** | `0.0667` |
| `Canonical_F_N16_R55` | `Arm 1b` | `0.9115` | **`0.9731`** | `0.1368` | **`0.9740`** | `0.5667` | **`0.0333`** |

### 5.2 Per-Scene LOSO Breakdown (`Canonical MR-25`) & Empty-Forest Clutter

Sources: [`aos_oof_per_scene.csv`](stage_11_6/aos_oof_per_scene.csv), [`empty_forest_vegetation_fp.csv`](stage_11_6/empty_forest_vegetation_fp.csv):

- **Scene gains (`Arm 0 → Arm 1 → Arm 1b` `OOF R25`):** `O1: 1.00→1.00→1.00` (FP `1.60→1.20→1.20`); `O2: 0.76→0.98→0.92` (`FP=0.00`); `O3: 1.00→1.00→1.00` (`FP=0.40`); `O4: 0.8966→1.00→1.00` (`FP=0.00`); `O5: 0.75→0.90→0.95` (`FP=0.60→0.60→0.80`); `O6: 0.8182→0.8182→1.00` (`FP=1.00`).
- **Unseen empty-forest raw clutter (`thr=0.30, area≥64`):** `F8`: `9.2` (`0.0277` px frac) → `7.2` (`0.0216`) → **`5.8` (`0.0178`)**; `F10`: `10.2` (`0.0385`) → `7.0` (`0.0227`) → **`5.4` (`0.0219`)**.

### 5.3 Context vs. Preserved Reference Baselines (Separate Protocol Rows!)

Source: [`aos_summary.csv`](stage_11_6/aos_summary.csv) (note: `strict_oof_loso` rows evaluate pooled `FROC25` across `pos30`, whereas preserved baselines reflect the `40`-vp canonical `MR-25` reference):

| Model / Reference | Regime | `FROC25@0.425` | `AP25` | `AP50` | `LOSO R25` | `LOSO FP25/img` | `empty_FP` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Arm 0: No-Distill Control` | `strict_oof_loso` | `0.6875` | `0.9477` | `0.1645` | `0.8750` | `0.6000` | `0.1333` |
| `Arm 1: Feat KD (cos+L2)` | `strict_oof_loso` | `0.9427` | `0.9646` | `0.1088` | `0.9635` | `0.5333` | `0.0667` |
| `Arm 1b: Feat+Prob KD` | `strict_oof_loso` | `0.9115` | `0.9731` | `0.1368` | **`0.9740`** | `0.5667` | `0.0333` |
| `ViT-S Web (16C.7 ref)` | `preserved_baseline` | **`0.9948`** | **`0.9837`** | `0.3143` | **`0.9750`** | **`0.3333`** | **`0.0000`** |
| `ConvNeXt-Tiny Web (11.5 ref)` | `preserved_baseline` | `0.9896` | `0.9711` | `0.0955` | `0.9550` | `0.5000` | `0.0500` |
| `ViT-L SAT-493M (11.2 ref)` | `preserved_baseline` | `0.9688` | `0.9603` | `0.3223` | `0.9250` | `0.4667` | `0.0000` |
| `DINOvTree-B QT (11.4 ref)` | `preserved_baseline` | `0.9635` | `0.9723` | `0.1572` | `0.9355` | `0.5000` | `0.2167` |
| `Thermal YOLO11s (ref)` | `preserved_baseline` | `0.4063` | `0.6365` | **`0.4649`** | `0.3777` | `0.5667` | `0.0500` |

---

## 6. Paired Bootstrap Statistical Tests (`B = 2,000`)

Source: [`paired_bootstrap_ci.csv`](stage_11_6/paired_bootstrap_ci.csv):

| Contrast | Dataset | Unit | Metric | Δ (B − A) | 95% CI | `p` (2-sided) |
|---|---|---|---|---:|---|---:|
| `Arm 1 − Arm 0` | `IR_val600_matched_a64` | `image_600` | `R50` | `−0.0233` | `[−0.0383, −0.0100]` | **`0.000`** |
| `Arm 1 − Arm 0` | `IR_val600_matched_a64` | `image_600` | `FP50/img` | **`−0.0750`** | `[−0.1150, −0.0350]` | **`0.000`** |
| `Arm 1 − Arm 0` | `IR_val600_matched_a64` | `image_600` | `F1_50` | `+0.0159` | `[−0.0049, +0.0348]` | `0.125` |
| `Arm 1 − Arm 0` | `AOS_OOF_MR25` | `vp_30` | `R25` | **`+0.0885`** | `[+0.0455, +0.1330]` | **`0.001`** |
| `Arm 1 − Arm 0` | `AOS_OOF_MR25` | `scene_6` | `R25` | **`+0.0885`** | `[+0.0136, +0.1696]` | **`0.030`** |
| `Arm 1 − Arm 0` | `AOS_OOF_MR25` | `scene_6` | `FP25/img` | `−0.0667` | `[−0.2000, 0.0000]` | `0.660` |
| `Arm 1 − Arm 0` | `AOS_OOF_Integral_C2` | `scene_6` | `R25` | **`+0.1719`** | `[+0.1387, +0.2083]` | **`0.000`** |
| `Arm 1b − Arm 0` | `IR_val600_matched_a64` | `image_600` | `FP50/img` | **`−0.1017`** | `[−0.1433, −0.0616]` | **`0.000`** |
| `Arm 1b − Arm 0` | `IR_val600_matched_a64` | `image_600` | `F1_50` | **`+0.0281`** | `[+0.0079, +0.0477]` | **`0.007`** |
| `Arm 1b − Arm 0` | `AOS_OOF_MR25` | `vp_30` | `R25` | **`+0.0990`** | `[+0.0619, +0.1397]` | **`0.000`** |
| `Arm 1b − Arm 0` | `AOS_OOF_MR25` | `scene_6` | `R25` | **`+0.0990`** | `[+0.0318, +0.1640]` | **`0.002`** |
| `Arm 1b − Arm 0` | `AOS_OOF_Integral_C2` | `scene_6` | `R25` | **`+0.1771`** | `[+0.1412, +0.2148]` | **`0.000`** |
| `Arm 1b − Arm 1` | `IR_val600_matched_a64` | `image_600` | `FP50/img` | **`−0.0267`** | `[−0.0517, −0.0033]` | **`0.025`** |
| `Arm 1b − Arm 1` | `AOS_OOF_MR25` | `vp_30` | `R25` | `+0.0104` | `[−0.0237, +0.0450]` | `0.616` |
| `Arm 1b − Arm 1` | `AOS_OOF_MR25` | `scene_6` | `R25` | `+0.0104` | `[−0.0328, +0.0813]` | `0.761` |

---

## 7. Honest Scientific Caveats & Limitations

1. **Fresh `Arm 0` vs. Preserved `16C.7` Teacher discrepancy:** Single-seed freshly trained `Arm 0` (`cal_hpo_0.425` selected `min_area=24, mean, thr=0.70`, yielding `IR FP50 = 0.9617`!) substantially underperformed the preserved `16C.7` teacher on AOS (`0.6875 / 0.8750 / 0.6000 / 0.1333` vs. `0.9948 / 0.9750 / 0.3333 / 0.0000`). Even under matched `a64/p90/0.99`, `Arm 0` had lower IR `AP` (`0.6580`), `AP75` (`0.7797`), and `R50` (`0.9467`) than `16C.7` (`0.6673 / 0.7938 / 0.9550`), reflecting single-seed/cache-order optimization variance. Therefore, Stage 11.6 provides strong evidence that **KD rescues cross-representation AOS generalization relative to its matched non-distilled control (`Arm 0`)**, **not** evidence that non-contrastive KD surpasses the preserved `16C.7` checkpoint.
2. **In-domain IR recall/AP trade-off:** Distilling toward AOS integral representations consistently reduced `ForestPersonsIR val600` recall (`−2.0` to `−2.3 pp`, `p=0.000`) and `AP/AP75` (`−5.2` to `−6.3 pp`), even while significantly suppressing IR false positives (`−7.5` to `−10.2` FP per 100 images, `p=0.000`).
3. **Marginal value of soft-probability KD (`Arm 1b` vs. `Arm 1`):** Soft-prob BCE KD was statistically indistinguishable from feature KD alone on AOS (`ΔR25=+0.0104, vp p=0.616, scene p=0.761`), yielding only secondary gains in IR `a64 FP50` (`−0.0267, p=0.025`) and empty-forest clutter (`5.8/5.4` vs. `7.2/7.0`).
4. **AOS `LOSO FP25` budget overshoot & denominator note:** Both distilled arms exceeded the `0.425` FP/image budget on `LOSO` AOS (`0.5333` / `0.5667`), driven mainly by `O1` (`1.20`) and `O6` (`1.00`). Additionally, `OOF` pooled `FROC25` in `aos_oof_families.csv` spans `pos30` viewpoints whereas the preserved `16C.7` reference spans `40` viewpoints — they are reported in separate `regime` rows for strict transparency.
5. **Online W&B step-monotonicity & telemetry retries:** Logging `step=ep` across sequential models triggered benign W&B monotonicity warnings when `arm1_O6` and `arm1b_O6` restarted `epoch=1..10` after `arm0` reached step `10`, and transient DNS retries occurred on the OTel metrics endpoint. All `13` complete 10-epoch training curves are stored accurately in [`training_history.csv`](stage_11_6/training_history.csv) and plotted locally; the W&B run [`b1sihjtp`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/b1sihjtp) finished cleanly with `5` files, `5` media images, and `10` artifacts synced.

---

## 8. Deliverables & Artifact Integrity

- **Code & Configs:** `src/forestpersons/segmentation/self_distillation.py`, `scripts/run_stage11_6_self_distillation.py`, `configs/publication/stage_11_6_self_distillation.json`, `configs/publication/stage_11_6_cuda_cluster_template.sh`, `tests/test_stage11_6_self_distillation.py`.
- **Sanitized Exports (`docs/publication/stage_11_6/`):** `10` CSVs + [`stage_11_6_summary.json`](stage_11_6/stage_11_6_summary.json).
- **Local Figures (`outputs/stage11_6_self_distillation/figures/`, visually verified outside Git):** `01_distillation_architecture_and_loso_protocol.png`, `02_training_and_feature_alignment_curves.png`, `03_ir_val600_and_froc_comparison.png`, `04_aos_oof_single_integral_mr25.png`, `05_aos_per_scene_loso_and_empty_fp.png`, `06_feature_alignment_heatmaps.png`, `07_probmap_gallery_and_failure_cases.png`.
- **Preserved Workbook SHA-256 Digests (verified byte-identical):**
  - 116-sheet internship workbook: `0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`
  - Stage 11.2 (9-sheet): `8d1543c83a0ed57b9d3ecc851d80974bb4aa51d32d17bca9eb2cd5554d1d8991`
  - Stage 11.3 (20-sheet): `e1de0e686121360f379138b76e6d2f200afb0b1cd56bbe84ebb5e631d697bc16`
  - Stage 11.4 (29-sheet): `a23421c9b9ec400562a69e97158288938855b50695cfa1f8d4b9334bb3479a9c`
  - Stage 11.5 (39-sheet): `2bc6cadcb4d3166006d58b6d176846eb2b9ab1b55c04f2288c01f5ce3d7f5e81`
  - **New Stage 11.6 (49-sheet):** `e161d9c8ddb6acdac56911e70ec967ff9bb55b809bb1261dac2407b0d83a9b24`

---

## 9. Recommendation for Next Step (Stage 11.7)

**Wait for explicit approval before proceeding.** For **Stage 11.7 — Contrastive Distillation Loss**, we recommend:
1. Reusing the exact 6-fold scene-disjoint LOSO protocol and `0.0 px` aligned MR-18C pairs from Stage 11.6, adding a **multi-seed stability check** (e.g., 3 seeds on `Arm 0` or warm-started control) and fixing the `cal_hpo` floor (e.g., comparing `a64/p90` vs. unconstrained `cal_hpo_0.425`) so the non-distilled baseline cannot collapse into `min_area=24 / FP50=0.96`.
2. Comparing **non-distilled**, **Stage 11.6 non-contrastive FAPM KD (`Arm 1`)**, and **InfoNCE / CRD-style spatial contrastive distillation** (with an explicit hard-negative audit avoiding same-person multi-view collisions and warm-vehicle/rock distractors seen in `O2`), testing whether contrastive separation keeps **`LOSO FP25 ≤ 0.425`** and surpasses the preserved `16C.7` baseline (`0.9948 / 0.9750 / 0.3333 / 0.0000`) **without** sacrificing in-domain `IR val600` recall.
3. Fixing W&B step logging to use monotonically increasing per-fold keys (`arm/fold/epoch`) instead of resetting `step=ep`.
