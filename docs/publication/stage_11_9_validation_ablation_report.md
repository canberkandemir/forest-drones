# Stage 11.9 Technical Report — Independent Validation and Statistical Ablation

**Status:** `COMPLETED_AWAITING_APPROVAL` (stopped prior to **Stage 11.10 — Final Publication Benchmark and Model Selection**; zero manuscript writing started).
**Compute & Tracking:** Apple M4 MPS (`256 × 320`, FP32, `4,742.6 s`), online W&B run [`qn84fsjt`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/qn84fsjt) (`summary/boot_total_tests = 71`, `sig_raw = 34`, `sig_holm = 26`).
**Note on runner exit:** All phases (`A`–`F`), all `8` new multi-seed checkpoints, all `7` PNG figures, the cumulative `81`-sheet workbook, all `12` sanitized CSVs, and W&B metric syncing completed cleanly; the final line raised `AttributeError` on `tracker.active` (image-upload guard only), patched immediately to `getattr(tracker, "run", None) is not None` in [`run_stage11_9_validation_ablation.py`](../../scripts/run_stage11_9_validation_ablation.py). Five figures (`fig1`, `fig3`, `fig4`, `fig6`, `fig7`) were also cosmetically polished from the saved CSVs to eliminate minor label clipping/overlap after visual inspection.

---

## 1. Executive Summary & What Actually Survives Rigor

Stage 11.9 puts every major claim from Stages `11.1–11.8` under four formal tests: **(i)** exact **Holm–Bonferroni** step-down multiplicity correction across `71` paired tests (`B = 5,000` bootstrap draws, `Cohen's d_z`, exact sign-flip permutation p-values for `n ≤ 12`), **(ii)** a bounded **3-seed stability check** (`20261210`, `20261211`, `20261212`; `8` new checkpoints), **(iii)** a **`cal100` calibration-set bootstrap stability audit** (`B_cal = 200`), and **(iv)** **independent non-TEST cross-dataset transfer on `POP`** (`F13/F14 → F15/F16`, grayscale LWIR, `542` persons).

| Core Claim Audited | Raw Test | After Holm–Bonferroni & Controls | Verdict |
|---|---|---|---|
| **Pseudo-mask vs. Box-mask supervision** | AOS `MR-25 R25`: `+0.5752` (`p = 0.0004`) | **`p_exact = 0.03125`, `p_holm = 0.0032` (`6/6` scenes)**; IR `FP50 −0.2333`, `F1 +0.0495` (`p_holm = 0.0096`); Tier 2 `vis_BIoU +0.1526` (`p_holm = 0.0035`) | **ROBUST** (inverted on POP ZS `−0.0650, p_holm = 0.0032`) |
| **Satellite pretraining (`ViT-L SAT − Web`)** | IR `val600 R50`: `+0.0433` (`p = 0.0004`) | **`p_holm = 0.0096`** (`+32/−6`); POP recal `R50 +0.0607` (`p_holm = 0.0032`); AOS `R25` **NS** (`−0.0274, p_exact = 0.875, p_holm = 1.000`) | **ROBUST on IR/POP-recal; NS on AOS** |
| **`ViT-L SAT − ViT-S` on AOS (`n = 6` scenes)** | AOS `R25`: `−0.0727` (`p = 0.0320`) | **`p_exact = 0.2500`, `p_holm = 0.2240` (NS)** — viewpoint `p_holm = 0.0064` holds, scene-level does NOT | **SMALL-SAMPLE LIMITED** (`n = 6`) |
| **`DINOvTree-B QT − ViT-B Web`** | IR `R50 Δ = 0.0000`; AOS `R25 Δ = +0.0008` | **All null on IR & AOS** (`p_holm = 1.000`); slightly *worse* on POP recal (`−0.0338, p_holm = 0.0044`) | **NULL / NO IR-AOS GAIN** |
| **Distillation (`Arm 1` / `Arm 2` vs. `Arm 0`)** | AOS `cal_hpo` gap reversed by `matched_a64` | **Negative on IR `R50`** (`−0.0233/−0.0333, p_holm = 0.015/0.010`), **negative on POP ZS** (`−0.0725/−0.0679, p_holm = 0.0032`), **NS on AOS scenes** (`p_exact = 0.50/0.25`), **positive on Tier 2 `vis_BIoU`** (`+0.0412/+0.0312, p_holm = 0.0035`) | **BOUNDARY-POSITIVE, RECALL-NEGATIVE** |
| **`cal100` HPO stability (`min_area < 64`)** | Single point estimates varied (`a24..a96`) | **`Arm 0`: `59%` `<64` (`H = 2.20 b`); `ViT-L SAT`: `66%` (`H = 2.31 b`); `ConvNeXt-T`: `68%` (`H = 1.66 b`)** | **CONFOUND CONFIRMED** |
| **3-seed variance (`IR val600` & `AOS`)** | Prior stages used 1 seed (`20261210`) | `AOS a64` rock-solid (`Arm 0: 0.971 ± 0.008`, `CV = 0.82%`); **`IR F1@50` noisy** (`Arm 0: ±0.044`, `ConvNeXt-T: ±0.090`) | **DO NOT OVERCLAIM `±0.02` 1-SEED IR F1** |

---

## 2. Primary Cross-Benchmark Matrix (`matched_a64` & `POP` Flight-Disjoint)

All 10 preserved primary checkpoints were verified by SHA-256 prior to evaluation and evaluated under identical `matched_a64` (`mask = 0.30, min_area = 64, p90, thr = 0.99`) rules across **ForestPersonsIR `val600`**, **Real AOS `Zenodo 4024677` (`O1–O6` + empty `F8/F10`)**, and **POP `development200` (`F15/F16`, `542` GT, `med_side = 54.0 px`)** ([`primary_models_summary.csv`](stage_11_9/primary_models_summary.csv)).

| Model | IR `R50` | IR `FP50` | IR `F1@50` | IR `AP50` | AOS `R25` | AOS `FP25` | AOS `AP50` | Empty `FP` | POP ZS `R50` | POP ZS `FP50` | POP RC `R50` | POP RC `FP50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ViT-S Pseudo (16C.7)` | 0.9550 | 0.3067 | 0.8445 | 0.9237 | **0.9844** | 0.3333 | 0.3143 | **0.0000** | 0.1587 | 2.900 | 0.0590 | **0.355** |
| `ViT-S Box (16C.7)` | 0.9617 | 0.5400 | 0.7688 | **0.9336** | 0.3698 | 0.6333 | 0.2392 | **0.0000** | **0.2251** | 2.525 | 0.1310 | 0.565 |
| `ViT-L Web (11.3)` | 0.9300 | 0.2400 | 0.8571 | 0.8982 | 0.9427 | 0.6333 | 0.0573 | **0.0000** | 0.1365 | 1.010 | 0.1365 | 1.010 |
| `ViT-L SAT (11.2)` | **0.9733** | 0.2900 | 0.8601 | 0.9321 | 0.9219 | 0.3000 | **0.3487** | **0.0000** | 0.1568 | 2.940 | 0.2030 | 2.875 |
| `ConvNeXt-T (11.5)` | 0.9400 | 0.2800 | 0.8468 | 0.9134 | 0.9688 | 0.3667 | 0.1141 | 0.0833 | 0.1956 | 2.200 | 0.2251 | 0.970 |
| `ViT-B Web (11.4)` | 0.9467 | 0.1900 | 0.8861 | 0.9122 | 0.9479 | 0.4333 | 0.1062 | 0.1333 | 0.1956 | 0.905 | **0.2731** | 1.205 |
| `DINOvTree-B (11.4)` | 0.9467 | **0.1833** | **0.8889** | 0.9207 | 0.9479 | 0.5000 | 0.1572 | 0.2167 | 0.1863 | **0.645** | 0.2288 | 0.985 |
| `Arm 0 (NoKD, 11.6)` | 0.9467 | 0.3383 | 0.8286 | 0.9071 | 0.9792 | **0.2667** | 0.2228 | **0.0000** | 0.2122 | 2.090 | 0.2288 | 1.115 |
| `Arm 1 (Feat KD, 11.6)` | 0.9233 | 0.2633 | 0.8445 | 0.8718 | 0.9583 | 0.3000 | 0.1236 | 0.0167 | 0.1218 | 0.985 | 0.1531 | 1.215 |
| `Arm 2 (Ctr KD, 11.7)` | 0.9133 | 0.2650 | 0.8386 | 0.8169 | 0.9219 | 0.3000 | 0.2583 | 0.0833 | 0.1273 | 1.280 | 0.0996 | 0.590 |

Fold-averaged POP zero-shot (`mean_O1_O6`, eliminating single-fold bias) confirmed the same distillation drop: `Arm 1`: `R50 = 0.1310, FP50 = 1.4017`; `Arm 2`: `R50 = 0.1436, FP50 = 1.3717` ([`pop_dev200_transfer.csv`](stage_11_9/pop_dev200_transfer.csv)).

---

## 3. Bounded 3-Seed Stability (`20261210`, `20261211`, `20261212`)

Eight new lightweight checkpoints were trained on Apple M4 MPS (`126–353 s` each; exact SHA-256 digests in [`multiseed_checkpoints.csv`](stage_11_9/multiseed_checkpoints.csv)), evaluated alongside reused seed `20261210` ([`multiseed_summary.csv`](stage_11_9/multiseed_summary.csv)). Note that `Arm 1 (O6)` and `Arm 2 (O6)` evaluate strictly on held-out scene **`O6`** (`5` viewpoints), whereas `Arm 0` and `ConvNeXt-T` evaluate across all `6` positive scenes (`O1–O6`).

| Arm | `IR a64 R50` (mean ± SD) | `IR a64 F1@50` (mean ± SD) | `AOS hpo R25` (mean ± SD) | `AOS a64 R25` (mean ± SD) | `AOS a64 FP25` (mean ± SD) | `POP a64 R50` (mean ± SD) |
|---|---:|---:|---:|---:|---:|---:|
| `arm0_nodistill` (`O1–O6`) | 0.9495 ± 0.0144 | 0.8017 ± 0.0443 | 0.9323 ± 0.0502 | **0.9705 ± 0.0080** | **0.3000 ± 0.0333** | 0.2042 ± 0.0367 |
| `convnext_tiny_web` (`O1–O6`) | **0.9533 ± 0.0115** | 0.8104 ± 0.0895 | 0.8490 ± 0.2166 | 0.9532 ± 0.0317 | 0.4111 ± 0.0770 | 0.2036 ± 0.0083 |
| `arm1_feat_kd_O6` (`O6`) | 0.9283 ± 0.0361 | 0.8326 ± 0.0167 | 0.6515 ± 0.2887 | 0.8182 ± 0.0000 | 1.0000 ± 0.0000 | 0.1409 ± 0.0228 |
| `arm2_contrastive_kd_O6` (`O6`) | 0.9389 ± 0.0227 | **0.8482 ± 0.0244** | 0.8182 ± 0.0909 | 0.8636 ± 0.0455 | 1.0000 ± 0.0000 | 0.1046 ± 0.0214 |

**Key takeaway:** Locking `min_area = 64, p90, thr = 0.99` slashes `AOS` recall variance dramatically relative to `cal_hpo_0.425` (`Arm 0`: `SD 0.0502 → 0.0080`; `ConvNeXt-T`: `0.2166 → 0.0317`; `Arm 1 O6`: `0.2887 → 0.0000`). On `IR val600`, recall is stable (`SD ≈ 0.012–0.014` for non-distilled models), **but `F1@50` fluctuates strongly with false-positive drift (`ConvNeXt-T` range `0.7085–0.8760`!)**. Single-seed `IR F1` differences smaller than `~0.05` are therefore within seed noise.

---

## 4. `cal100` Calibration-Set Bootstrap Stability (`B_cal = 200`)

Bootstrapping the `100` calibration images (`FP50 ≤ 0.425/img`) directly explains Stage 11.6's apparent `Arm 0` lag ([`calibration_stability_cal100.csv`](stage_11_9/calibration_stability_cal100.csv)):

- **Unstable (`P(min_area < 64) ≥ 59%`):** `ConvNeXt-T` (`68.0%`, `H = 1.66 b`), `ViT-L SAT` (`66.0%`, `H = 2.31 b`), `ViT-S Box` (`60.0%`, `H = 1.55 b`), and **`Arm 0 (NoKD)`** (`59.0%`, `H = 2.20 b`; point estimate `a24/mean/0.70` was **not** even its modal draw `m0.30_a64_p90_t0.99`, `32.5%`!).
- **High-area drift:** `Arm 2 (Ctr)` picked `min_area = 96` in `65.0%` of draws (`H = 1.88 b`).
- **Highly stable (`P(=64) ≥ 94.5%`):** `DINOvTree-B` (`H = 0.69 b`, modal `89.0%`), `Arm 1 (Feat)` (`H = 1.04 b`, `99.5%`), `ViT-B Web` (`H = 1.12 b`, `99.5%`), and `ViT-S Pseudo` (`94.5%`, `H = 1.80 b`).

---

## 5. Independent Non-TEST Cross-Dataset Transfer (`POP` & Locked `AIResQ`)

- **Severe domain shift on `POP` (`F15/F16`, `200` imgs, `542` GT):** Every model drops sharply from `IR val600` (`0.91–0.97` → `0.12–0.23` zero-shot `R50`), driven overwhelmingly by **flight `F16`** (`R50 = 0.014–0.129, FP50 = 1.11–4.86/img` vs. `F15` `R50 = 0.186–0.324, FP50 = 0.18–1.72/img`; [`pop_dev200_per_flight.csv`](stage_11_9/pop_dev200_per_flight.csv)).
- **Recalibration fails flight shift:** Fitting `POP cal200 (F13/F14)` under `FP50 ≤ 0.425/img` still violated `0.425 FP/img` on `F15/F16` for **`9 / 10` models** (`0.565–2.875 FP/img`; only `ViT-S Pseudo` stayed feasible at `0.355` with `R50 = 0.0590`).
- **External provenance ([`external_benchmark_provenance.csv`](stage_11_9/external_benchmark_provenance.csv)):** Historical locked `AIResQ` transfer (`AIResQ_Benchmark.zip` **NOT** reopened; cited verbatim from [`phase16c2_airesq_locked_transfer_2026-12-10.md`](../reports/phase16c2_airesq_locked_transfer_2026-12-10.md)) showed even steeper negative transfer (`YOLO11s / Frozen MVR / LoRA MVR`: `R50 = 0.0288 / 0.0076 / 0.0076`, `FP = 1.91 / 1.36 / 1.49`).

---

## 6. Cluster Variance & Small-Sample Power Ceiling

- **`ForestPersonsIR val600` sequences ([`ir_val600_per_sequence.csv`](stage_11_9/ir_val600_per_sequence.csv)):** `Seq 077` is saturated (`R50 = 0.995–1.000, FP ≤ 0.010`), `Seq 052` drives FP spikes (`FP50 = 0.335–1.060`), and **`Seq 073` drives nearly all recall variance** (`R50`: `ViT-L SAT = 0.940` vs. `ViT-L Web = 0.805` / `Arm 1 = 0.805` / `Arm 2 = 0.825`).
- **`Real AOS` scenes ([`aos_mr25_per_scene.csv`](stage_11_9/aos_mr25_per_scene.csv)):** `O1`, `O3`, and `O4` are essentially solved (`R25 = 1.000` for all pseudo-mask models). All separation comes from **`O5` (`0.650–0.950`)** and **`O6` (`0.773–1.000`, `FP = 0.80–1.20`)**. With only `n = 6` positive scenes, the exact mathematical floor for a two-sided paired sign-flip test is **`2 / 2⁶ = 0.03125`**, making it impossible for even unanimous `6/6` wins to survive strict Holm–Bonferroni across `≥ 2` scene-level contrasts at `α = 0.05`.

---

## 7. Preservation, Artifacts & Stop Gate

- **All `8` prior workbooks verified byte-identically** before and after execution: `116-sheet` (`0d78e120...`), `Stage 11.2` (`8d1543c8...`), `Stage 11.3` (`e1de0e68...`), `Stage 11.4` (`a23421c9...`), `Stage 11.5` (`2bc6cadc...`), `Stage 11.6` (`e161d9c8...`), `Stage 11.7` (`8616a8e1...`), `Stage 11.8` (`f76dd23a...`).
- **Cumulative workbook:** `LogXY_Publication_Benchmark_Stage11_9.xlsx` (**`81` sheets** = `71` preserved + `10` new Stage 11.9 sheets; `SHA-256: 26872f5ce3f538ecf0a45ff6eacd68d3550be41bd430b90fc26864fdd3ef74e6`).
- **Exports & figures:** `12` sanitized Unix-LF CSVs + [`stage_11_9_summary.json`](stage_11_9/stage_11_9_summary.json) in `docs/publication/stage_11_9/`; `7` visually inspected local 200 DPI PNGs under `outputs/stage11_9_validation_ablation/figures/`.
- **Portable cluster expansion:** [`stage_11_9_cuda_multiseed_template.sh`](../../configs/publication/stage_11_9_cuda_multiseed_template.sh) provides the SLURM/Linux CUDA 5-seed scaling recipe (`20261210–20261214`).
- **Protected `TEST` splits untouched:** `test1376`, `AOS F0–F7/F9/F11`, `POP protected_test900.json`; `AIResQ_Benchmark.zip` not reopened. Both bibliographies (`225/225`, `237/237`) unchanged.
- **Next step (awaiting explicit approval):** **Stage 11.10 — Final Publication Benchmark and Model Selection** (freeze the minimal, peer-review-safe claim set separating real AOS static findings, IR sequence findings, POP/AIResQ domain-shift limits, and synthetic Tier 2 boundary evidence).
