# Stage 11.9 Pre-Execution Specification Freeze — Independent Validation and Statistical Ablation

**Frozen before Stage 11.9 execution.** Preserves Stages `11.1`–`11.8`, all **8** prior workbooks byte-identically, and both bibliographies (`225` internship entries, `237` publication entries).

---

## 1. Scope & Non-Negotiable Locks

- **Protected `TEST` splits strictly untouched:** `ForestPersonsIR test1376`, `AOS Zenodo 4024677` flights `F0–F7, F9, F11`, and `POP protected_test900.json`. `AIResQ_Benchmark.zip` is **not** reopened; only already-locked historical transfer figures from [`phase16c2_airesq_locked_transfer_2026-12-10.md`](../reports/phase16c2_airesq_locked_transfer_2026-12-10.md) are cited for cross-dataset provenance.
- **Independent execution:** Apple M4 MPS (`256 × 320`, FP32, online W&B); portable Linux/CUDA 5-seed template provided in [`stage_11_9_cuda_multiseed_template.sh`](../../configs/publication/stage_11_9_cuda_multiseed_template.sh).
- **Stop gate:** Halt after Stage 11.9 (`COMPLETED_AWAITING_APPROVAL`) before **Stage 11.10** (Final Publication Benchmark & Model Selection) or manuscript writing (`11.11–11.12`).

---

## 2. Four Prespecified Ablation Factors

1. **Supervision (`Pseudo` vs. `Box`):** `ViT-S Web Pseudo (16C.7)` vs. `ViT-S Web Box-Mask (16C.7)` — identical architecture, backbone, training images, and seed.
2. **Post-processing & Calibration:** `cal_hpo_0.425` (`cal100`-selected thresholds/min-area) vs. `matched_a64` (`mask=0.30, min_area=64, p90, thr=0.99`), plus `min_area=48` vs. `64` and a `B_cal = 200` bootstrap-of-calibration stability audit quantifying `P(min_area < 64)` and selection entropy on `cal100`.
3. **Backbone & Pretraining:** `ViT-S/16 Web`, `ViT-L/16 Web`, `ViT-L/16 SAT-493M`, `ConvNeXt-Tiny Web`, `ViT-B/16 Web`, and `DINOvTree-B QT` under strictly matched `matched_a64` evaluation.
4. **Cross-Representation Distillation (`Thermal → AOS`):** `Arm 0 (No-Distill)`, `Arm 1 (Feat KD)`, `Arm 1b (Feat+Prob KD)`, `Arm 2 (Contrastive KD, τ=0.10, fn=0.85, r=1)`, and `Arm 2b (Feat+Contrastive KD)` under both `strict_oof_loso` and `matched_a64_oof_loso`.

---

## 3. Bounded 3-Seed Stability Design (Apple M4 MPS)

- **Seeds:** `20261210` (reused verified Stage 11.5–11.7 checkpoints), `20261211`, `20261212` (`n = 3` seeds/arm, exact `t_{0.975, 2} = 4.30265` 95% Student-t CI half-widths).
- **Arms (`8` new lightweight checkpoints):**
  - `arm0_nodistill` (`ViT-S/16 Web`, `L_seg` only — quantifies single-seed variance vs. `16C.7`)
  - `convnext_tiny_web` (`ConvNeXt-Tiny Web`, `L_seg` only — checks stability of `IR val600` leader)
  - `arm1_feat_kd_O6` (Feature KD trained on `O1–O5`, held-out `O6` excluded)
  - `arm2_contrastive_kd_O6` (Contrastive KD trained on `O1–O5`, held-out `O6` excluded)
- **Protocol:** `256 × 320` FP32, `10` epochs, identical `train400` pseudo-masks, `AdamW(lr=3e-4, wd=1e-4)`, grad clip `5.0`, evaluated on `IR val600`, `Real AOS` (`MR-25`), and `POP development200` under both `cal_hpo_0.425` and `matched_a64`.

---

## 4. Independent Non-TEST Cross-Dataset Protocol (`POP`)

- **Data verified grayscale LWIR:** `POP val` JPEGs (`1024 × 1280`, 3 identical channels `max|R-G|=max|R-B|=0.0`).
- **Flight-disjoint splits:**
  - `calibration200`: flights `F13`, `F14` (`200` imgs, `653` persons) — used **only** for Protocol 2 target recalibration (`FP50 <= 0.425/img`).
  - `development200`: flights `F15`, `F16` (`200` imgs, `542` persons) — held-out evaluation split (`Protocol 1`: zero-shot `matched_a64`; `Protocol 2`: `POP cal200`-locked).
  - `protected_test900.json`: **strictly locked and never read**.
- **Distilled arms (`Arm 1`, `Arm 2`):** Evaluated across **all 6 LOSO folds (`O1–O6`)** and fold-averaged to eliminate cherry-picking a single fold.

---

## 5. Statistical Rigor & Small-Sample Limits

- **Bootstrap draws:** `B = 5,000` paired resamples (`seed = 20261210`) yielding mean difference, percentile 95% CI, paired `Cohen's d_z`, win/tie/loss counts, and two-sided bootstrap p-value.
- **Multiplicity correction:** Exact **Holm–Bonferroni** step-down adjustment applied independently within 7 prespecified comparison families (`ir_val600_matched_a64`, `aos_mr25_viewpoint_matched_a64`, `aos_mr25_scene_matched_a64`, `aos_mr25_distillation_cal_vs_a64`, `pop_dev200_zeroshot_a64`, `pop_dev200_recal0425`, `synthetic_boundary_tier2`).
- **Small-sample ceiling (`n = 6` AOS scenes `O1–O6`):** Exact two-sided paired sign-flip permutation p-value is computed alongside bootstrap for every `n <= 12` comparison; for `n = 6`, the mathematical minimum achievable two-sided exact p-value is `2 / 2^6 = 0.03125` (so even unanimous 6/6 scene wins cannot survive strict Holm correction across `>= 2` comparisons at `α = 0.05`!).
- **Cluster variance:** `ForestPersonsIR val600` (`seq 052 / 073 / 077`) and `POP development200` (`F15 / F16`) per-sequence/per-flight breakdowns are reported alongside pooled metrics.
