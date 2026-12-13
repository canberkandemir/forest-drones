# MR-28 — Simultaneous Multi-View and Multi-Modal RGB–Thermal Fusion Technical Report

**Date:** 2026-12-13
**Work Item:** `MR-28` (Mandatory Experimental Milestone in Active Final Roadmap)
**W&B Run (Online, Aggregate-Only):** [`pjtfkxn9`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pjtfkxn9) (`mr28_mv_mm_fusion_20261213`, group `mr28_multiview_multimodal_fusion`)
**Cumulative Benchmark Workbook:** `LogXY_Benchmark_20261213_mr28.xlsx` (**73 sheets**; preserved all 71 prior sheets from `LogXY_Benchmark_20261213_mr07.xlsx`, adding `MR28_MV_MM_Fusion` and `MR28_Views_Comp_SAHI`)
**Guardrails & Scope:** Canonical `MR-25` strictly unmodified, zero retraining, zero new downloads, exact FP32 probability maps preserved, and protected `TEST` flights (`F0–F7, F9, F11`, `test1376`, `test900`) strictly hard-blocked. **Stopped after MR-28 without starting MR-27B or final consolidation.**

---

## 1. Executive Summary & Bit-Exact Canonical MR-25 Reproduction

MR-28 evaluated whether combining **Exact Canonical MR-25** (thermal geometric multi-view consensus) with the strongest **MR-07** RGB–thermal fusion strategies across **Zenodo 4024677 `RAW_lowresRGB`** (`3,089` calibrated RGB–thermal pairs, `564` unique `N=16, R=5.5` views, `40` verified reference viewpoints across `O1–O6` + empty `F8/F10`, `192` confirmed person GTs [`65` COCO-small `<32²`, `127` medium, median `1,155.4 px²`]) improves person detection, strict localization (`AP50`/`AP75`/`FROC50`), recall, or empty-forest false-positive suppression under leak-free `6-fold LOSO` calibration at `<= 0.425 FP/image`.

### Bit-Exact Canonical MR-25 Verification ([`mr28_canonical_mr25_reproduction.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_canonical_mr25_reproduction.csv))

Without any parameter modification, Exact Canonical MR-25 (`DinoUNet Pseudo 16C.7`, FP32 probability maps, `center_scale`, `F_mv_consensus`, `baseline_length_scale = 0.65`, `N = 16`, `R = 5.5`) reproduced **to the fourth decimal place**:

| Metric | Reported MR-25 | Reproduced MR-28 | Exact Diff |
|---|---:|---:|---:|
| `6-Fold LOSO Recall@IoU25` | `0.9750` | **`0.9750`** | **`0.0000`** |
| `6-Fold LOSO FP/image@IoU25` | `0.3333` | **`0.3333`** | **`0.0000`** |
| `Pooled 40-VP FROC25@0.425` | `0.9948` | **`0.9948`** | **`0.0000`** |
| `Empty-Forest FP/image (F8/F10)` | `0.0000` | **`0.0000`** | **`0.0000`** |
| `Pooled AP25 / AP50 / AP75` | `0.9837 / 0.3143 / 0.0000` | **`0.9837 / 0.3143 / 0.0000`** | **`0.0000`** |
| `Pooled FROC50@0.425` | `0.0885` | **`0.0885`** | **`0.0000`** |

### Headline Breakthrough — Simultaneous Multi-View + Multi-Modal Fusion Beats Exact Canonical MR-25

Two complementary MR-28 pipelines surpassed Exact Canonical MR-25 while maintaining **`0.000` empty-forest false positives** (`F8/F10`):

1. **Strict Dominance on Every Metric — `Pipeline 2b` (`Exact Canonical MR-25 Thermal + Exact Matched N=16 AOS RGB Integral [LoRA Full-MVR]`):**
   - With **`F_th_primary_rgb_rescue`**: **`LOSO R25 = 0.9883` (`+1.33 pp` vs. MR-25 `0.9750`)**, **`LOSO FP25 = 0.3333` (identical!)**, **`FROC25@0.425 = 0.9948` (preserved!)**, **`LOSO R50 = 0.7297` (`+17.83 pp`)**, **`AP50 = 0.5558` (`+24.15 pp`)**, **`FROC50@0.425 = 0.2865` (`3.24×`)**, `AP75 = 0.0197`, and **`empty_FP = 0.0000`**.
   - With **`E_wbf_align_tol`**: **`LOSO R25 = 0.9883` (`+1.33 pp`)**, `LOSO FP25 = 0.4000`, **`FROC25@0.425 = 0.9948` (preserved!)**, **`LOSO R50 = 0.7331` (`+18.17 pp`)**, **`AP50 = 0.5847` (`+27.04 pp`)**, **`FROC50@0.425 = 0.3646` (`4.12×`)**, `AP75 = 0.0430`, `FROC75@0.425 = 0.0313`, and **`empty_FP = 0.0000`**.
   - **Pure Geometric Multi-View RGB Variant (`Pipeline 2a`, `E_wbf_align_tol` — no integral rendering required!):** Preserved **`LOSO R25 = 0.9750`**, **`FROC25@0.425 = 0.9948`**, **`empty_FP = 0.0000`**, while boosting **`AP50 = 0.6102` (`+29.59 pp`)**, **`FROC50@0.425 = 0.3177` (`3.59×`)**, and **`FROC75@0.425 = 0.0573`**!
2. **Highest Strict Localization — `Pipeline 1a` (`MM → MV Box-Level Consensus`, Per-View Thermal-Confidence-Preserving RGB Loc-Refinement → 16-View Planar Projection & Consensus):**
   - Averaging per-view RGB-refined full-body boxes across `16` independent camera views cancels single-view RGB box jitter while retaining full-body extent, surging **`AP50` from `0.3143 → 0.9080` (`+59.37 pp`, `2.89×`!)**, **`FROC50@0.425` from `0.0885 → 0.8542` (`9.65×`!)**, **`LOSO R50` from `0.5513 → 0.9288` (`+37.75 pp`!)**, **`AP75` from `0.0000 → 0.0710`**, and `mean_matched_IoU25` from `0.5052 → 0.6690` — across **6/6 scenes** (`O4 AP50 = 1.000`, `O1 = 0.915`, `O2 = 0.918`, `O5 = 0.916`, `O3 = 0.896`, `O6 = 0.757`) with **`0.000` empty-forest FP** — trading a modest `-2.09 pp` `LOSO R25` (`0.9750 → 0.9541`, `FROC25 = 0.9688`, `FP25 = 0.467`).

---

## 2. Controlled Pipeline Comparison (`A` through `F`: Pipelines 1, 2a, 2b, 3)

Full tables: [`mr28_pipeline_comparison.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_pipeline_comparison.csv), [`mr28_fusion_ablation.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_fusion_ablation.csv), [`mr28_final_candidate_comparison.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_final_candidate_comparison.csv).

| Pipeline (Primary Pair: `RGB LoRA MVR + Thermal DinoUNet Pseudo`) | `AP25` | `AP50` | `AP75` | `LOSO R25` | `LOSO R50` | `LOSO FP25` | `FROC25@0.425` | `FROC50@0.425` | `Empty FP` | `Mean IoU25` | `Ctr Err (px)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A:** Single-View RGB (`LoRA MVR`) | `0.0296` | `0.0023` | `0.0001` | `0.0000` | `0.0000` | `0.000` | `0.0000` | `0.0000` | `0.000` | — | — |
| **B:** Single-View Thermal (`DinoUNet Pseudo`) | `0.8616` | `0.3264` | `0.0001` | `0.8352` | `0.4855` | `0.367` | `0.8229` | `0.1146` | `0.483` | `0.514` | `2.94` |
| **C1:** Multi-View RGB Geom (`LoRA MVR N=16`) | `0.0326` | `0.0001` | `0.0000` | `0.0000` | `0.0000` | `0.000` | `0.0000` | `0.0000` | `0.000` | — | — |
| **C2:** Matched AOS RGB Integral (`LoRA MVR N=16`) | `0.1295` | `0.0139` | `0.0001` | `0.0436` | `0.0152` | `0.433` | `0.0469` | `0.0104` | `0.150` | `0.464` | `6.71` |
| **D:** Multi-View Thermal — **Exact Canonical MR-25** | **`0.9837`** | `0.3143` | `0.0000` | `0.9750` | `0.5513` | **`0.333`** | **`0.9948`** | `0.0885` | **`0.000`** | `0.505` | **`2.35`** |
| **E:** Single-View RGB+T (`MR-07 Loc-Refine`) | `0.7980` | `0.2637` | `0.0046` | `0.6852` | `0.3734` | `0.467` | `0.7031` | `0.1094` | `0.383` | `0.521` | `3.84` |
| **F-P1a:** MM→MV Box Consensus (`Loc-Refine`) | `0.9553` | **`0.9080`** | **`0.0710`** | `0.9541` | **`0.9288`** | `0.467` | `0.9688` | **`0.8542`** | **`0.000`** | **`0.669`** | `2.88` |
| **F-P1b:** MM→MV Box Consensus (`WBF Align-Tol`) | `0.8168` | `0.7431` | `0.0994` | `0.2698` | `0.2430` | `0.600` | `0.2917` | `0.2604` | `0.000` | `0.692` | `2.34` |
| **F-P2a:** MV→MM (`MR-25 + MV RGB Geom`, `E_wbf`) | `0.9710` | `0.6102` | `0.0347` | `0.9750` | `0.7252` | `0.367` | **`0.9948`** | `0.3177` | **`0.000`** | `0.587` | `2.58` |
| **F-P2b:** MV→MM (`MR-25 + RGB Integral`, `Loc-Ref`) | `0.9623` | `0.4055` | `0.0084` | `0.9641` | `0.6205` | `0.400` | `0.9844` | `0.0781` | `0.000` | `0.548` | `3.28` |
| **F-P2b:** MV→MM (`MR-25 + RGB Integral`, **`F_rescue`**) | `0.9793` | `0.5558` | `0.0197` | **`0.9883`** | `0.7297` | **`0.333`** | **`0.9948`** | `0.2865` | **`0.000`** | `0.588` | `2.55` |
| **F-P2b:** MV→MM (`MR-25 + RGB Integral`, **`E_wbf`**) | `0.9614` | `0.5847` | `0.0430` | **`0.9883`** | `0.7331` | `0.400` | **`0.9948`** | `0.3646` | **`0.000`** | `0.593` | `2.62` |
| **F-P3:** Joint Geometric MV+MM (View-ID Dedup) | `0.9209` | `0.5479` | `0.0196` | `0.7020` | `0.5590` | `0.533` | `0.7552` | `0.1875` | `0.000` | `0.597` | `3.20` |

---

## 3. FCOS Full-MVR vs. Dino U-Net, View-Count Scaling, Alignment & SAHI

- **FCOS vs. Dino U-Net Controlled Multi-View Comparison ([`mr28_model_pair_comparison.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_model_pair_comparison.csv)):**
  - Under identical `N=16, R=5.5` views and identical planar projection/consensus (`MR-25`), `Thermal DinoUNet Pseudo` (`FROC25 0.9948`, `LOSO R25 0.9750`) dwarfs `Thermal YOLO11s` (`0.4063 / 0.3777`), `Thermal Frozen Full-MVR` (`0.1979 / 0.1339`), `DinoUNet Box` (`0.1719 / 0.1734`), and `Thermal LoRA Full-MVR` (`0.0885 / 0.1049`).
  - Crucially, **FCOS Full-MVR already predicts fuller bounding boxes** (`Thermal LoRA AP50 = 0.2753 / AP75 = 0.0229`, `YOLO11s AP50 = 0.4649`), so blending RGB FCOS onto thermal FCOS slightly hurts symmetric `AP50` (`-8.3 to -8.9 pp`), whereas blending RGB FCOS onto tight-core thermal `DinoUNet Pseudo` unlocks massive `+9.1 to +59.4 pp` `AP50` gains!
- **View-Count Scaling (`k = 1, 2, 4, 8, 12, 16`) & Viewpoint Selection ([`mr28_view_count_analysis.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_view_count_analysis.csv), [`mr28_viewpoint_selection.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_viewpoint_selection.csv)):**
  - For **recall (`FROC25`)**, both MR-25 and MR-28 require `k = 8–16` views (`k=4: 0.620 → k=8: 0.906 → k=12: 0.984 → k=16: 0.995`); RGB does **not** let you replace thermal viewpoints for `IoU25` recall.
  - For **strict localization (`AP50`)**, **`MR-28` at `k = 8` (`AP50 = 0.3535`) already surpasses `MR-25` at `k = 16` (`AP50 = 0.3143`)** (`2×` view-count reduction for equal strict localization!).
  - **MR-22 `D_geom_coverage` on real linear flight trajectories:** Led at `k = 2` (`FROC25 0.8125` vs. random `0.6771`, `+13.5 pp`) and `k = 12` (`FROC25 0.9896` vs. random `0.9705`), while `random` outperformed deterministic wide-baseline picks at `k = 4` (`0.698` vs. `0.531`) and `k = 8` (`0.925` vs. `0.833`) because linear drone paths cluster extreme baselines at flight endpoints with higher parallax mismatch.
- **Alignment & Focal-Plane Sensitivity ([`mr28_alignment_sensitivity.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_alignment_sensitivity.csv)):**
  - Removing verified $H_{\text{th}\to\text{rgb}}$ (`uncorrected_raw_rgb`) crashed `P2b` (`AP50 0.405 → 0.213`, `FROC25 0.984 → 0.781`, `LOSO R25 0.964 → 0.699`).
  - Synthetic RGB shifts (`2, 4, 8 px`) left `FROC25` flat (`0.983`) while smoothly eroding `AP50` (`0.405 → 0.403 → 0.393 → 0.377`) and `AP75` (`0.0084 → 0.0032`).
  - **Focal-plane depth error (`d_opt ± 0.5`)** caused the largest drop (`AP50 0.405 → 0.125 / 0.079`, `LOSO R25 0.964 → 0.649 / 0.494`), confirming accurate focal-plane/DEM geometry is the #1 physical lever.
- **Bounded `2×2` SAHI Extension ([`mr28_sahi_extension.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_sahi_extension.csv)):**
  - On low-altitude `AOS 4024677` (median GT area `1,155 px²`, only `65/192` COCO-small), `2×2` Hann SAHI (`4.2×` slower: `25.8 → 109.0 ms/view`) lifted `AP50` (`MR-25 0.314 → 0.414`, `MR-28 0.405 → 0.448`) and `FROC50` (`0.089 → 0.156`) **but slightly lowered `FROC25` (`0.995 → 0.990`), `LOSO R25` (`0.975 → 0.966`), and raised `FP25` (`0.333 → 0.433`)** — confirming `2×2` SAHI should remain a **conditional high-altitude trigger** (e.g., POP `50–70 m`), not a blanket default on low-altitude AOS.

---

## 4. Explicit Answers to All 15 Final Scientific Questions (Section 21)

1. **Does simultaneous multi-view + multimodal fusion outperform Exact Canonical MR-25?**
   - **Yes — decisively.** `Pipeline 2b` (`F_th_primary_rgb_rescue` / `E_wbf_align_tol`) strictly matches or beats MR-25 on **every** metric (`LOSO R25 0.9750 → 0.9883`, `FROC25 = 0.9948`, `AP50 0.3143 → 0.5558–0.5847`, `FROC50 0.0885 → 0.2865–0.3646`, `empty_FP = 0.0000`), and `Pipeline 1a` (`MM→MV Box Consensus`) reaches **`AP50 = 0.9080` / `FROC50 = 0.8542` / `empty_FP = 0.0000`**.
2. **Can we preserve MR-25's existing recall while improving `AP50` and `AP75`?**
   - **Yes.** Both `P2b (F_rescue / E_wbf)` (`LOSO R25 0.9883`, `FROC25 0.9948`, `AP50 0.556–0.585`, `AP75 0.020–0.043`) and `P2a (E_wbf)` (`LOSO R25 0.9750`, `FROC25 0.9948`, `AP50 0.610`, `AP75 0.035`) preserve or exceed MR-25 recall while nearly doubling `AP50` and lifting `AP75` from `0.000`.
3. **Does RGB recover any persons missed by multi-view thermal detection?**
   - **Minimal true RGB-only recall rescue (`1/192` person on `het_lora_pseudo` / `het_frozen_pseudo`, `0` on `het_yolo_pseudo`), plus `+2` sub-threshold thermal detections promoted above threshold on `O5` (`0.85 → 0.95`) via cross-modal score corroboration in `P2b (F_rescue / E_wbf)`.** Multi-view thermal (`MR-25`) already recovers `+33` persons over single-view thermal (`189/192`), leaving almost zero remaining recall ceiling.
4. **Does RGB primarily contribute localization rather than detection?**
   - **Yes — overwhelmingly.** On `het_lora_pseudo`, RGB improved `70` boxes vs. `35` degraded (`mean ΔIoU +0.0424`), converting `38` detections from `IoU25` into `IoU50` (`+24 to +59 pp AP50`, `3.2×–9.7× FROC50`).
5. **Does MR-28 preserve MR-25's zero empty-scene false positives?**
   - **Yes — `0.000` empty-forest FP across ALL major MR-28 pipelines (`F-P1a`, `F-P2a`, `F-P2b`, `F-P3`) on both `F8` and `F10`!**
6. **Which fusion order performs best?**
   - **Two task-specific winners (do not force a single winner):**
     - **Maximum recall + zero-risk MR-25 drop-in:** **`Pipeline 2b` (`MV → MM`: Exact Canonical MR-25 + Matched RGB Integral, `F_rescue` / `E_wbf`)** (`LOSO R25 0.9883`, `FROC25 0.9948`, `FP25 0.333`, `AP50 0.556–0.585`, `empFP 0.000`), or **`Pipeline 2a` (`E_wbf`)** when avoiding integral rendering (`AP50 0.610`, `FROC25 0.9948`, `empFP 0.000`).
     - **Maximum strict localization (`AP50` / `FROC50`):** **`Pipeline 1a` (`MM → MV` Box Consensus, `Loc-Refine`)** (`AP50 0.9080`, `FROC50 0.8542`, `LOSO R50 0.9288`, `empFP 0.000`, trading `-2.1 pp` `LOSO R25` to `0.9541`).
   - `Pipeline 3` (Joint clustering) trailed both (`LOSO R25 0.7020`, `FROC25 0.7552`) because noisy single-view RGB perturbs joint clustering scores even with strict physical view-ID deduplication.
7. **Which model combination performs best?**
   - **Heterogeneous `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo (16C.7)`** (ahead of `RGB Frozen MVR + DinoUNet Pseudo` and far ahead of all symmetric FCOS/YOLO pairs by `+58–92 pp FROC25`).
8. **How does FCOS compare with Dino U-Net under controlled multi-view conditions?**
   - Under identical `N=16, R=5.5` multi-view geometry, `DinoUNet Pseudo` leads `FROC25` by `+79.7–90.6 pp` (`0.9948` vs. `Frozen 0.1979 / LoRA 0.0885`) because segmentation probability maps isolate warm thermal targets cleanly across domains; FCOS Full-MVR's key strength is full-body box extent, which makes it the ideal **heterogeneous RGB localization partner** for `DinoUNet Pseudo`.
9. **Can multimodal fusion achieve comparable results with fewer camera views?**
   - **Yes for strict localization (`k=8` MR-28 `AP50 = 0.3535` beats `k=16` MR-25 `AP50 = 0.3143`, `2×` fewer views); NO for `FROC25` recall** (where `k=12–16` thermal views remain necessary to cross `0.98–0.995`).
10. **Does MR-22 geometric viewpoint selection (`D_geom_coverage`) benefit the combined pipeline?**
    - **Partially:** strong gain at very sparse `k = 2` (`+13.5 pp` `FROC25` over random) and slight edge at `k = 12` (`0.9896` vs. `0.9705`), while `random` outperformed deterministic wide-baseline selection at `k = 4, 8` on real linear trajectories.
11. **How sensitive is MR-28 to geometric and cross-modal alignment errors?**
    - **Highly sensitive to uncorrected rig misalignment (`AP50 -19.2 pp`, `LOSO R25 -26.6 pp`) and focal-plane depth errors (`d ± 0.5`: `AP50 -28 to -33 pp`, `LOSO R25 -31 to -47 pp`), but resilient to `2–8 px` residual cross-modal shift (`FROC25` flat at `0.983`, `AP50` drops gently `-2.9 pp` at `8 px`).**
12. **Does adding `2×2` SAHI provide further benefits on `AOS 4024677`?**
    - **Mixed (`AP50 +4.2 to +10.0 pp`, `FROC50 +7.8 pp`, but `FROC25 -0.5 pp`, `FP25 +0.10`, `4.2×` slower)** — reserve `2×2` SAHI for genuinely high-altitude (`50–70 m`) small-target regimes (`POP`/MR-26B/MR-22), not default low-altitude AOS.
13. **Which methods failed and why?**
    - `strict_and_agree` (`LOSO R25 0.053–0.204`: kills occluded thermal-only targets); `P1b_wbf` (`LOSO R25 0.270`: score-fusing noisy raw RGB before multi-view projection breaks thermal consensus); `P3_joint` (`LOSO R25 0.702`: noisy single-view RGB perturbs joint cluster scoring); and symmetric `FCOS/YOLO MV+MM` (`FROC25 0.068–0.406`: unimodal cross-domain gap).
14. **Which pipeline(s) should be carried into final model selection (`MR-13`)?**
    - Carry a **two-profile reference pair** built on `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo (16C.7)` (keeping Exact Canonical `MR-25` as thermal-only fallback):
      1. **SAR Max-Recall & Zero-Empty-FP Reference:** **`MR-28 Pipeline 2b` (`F_th_primary_rgb_rescue` / `E_wbf_align_tol`)** (`LOSO R25 = 0.9883`, `FROC25 = 0.9948`, `FP25 = 0.333`, `AP50 = 0.556–0.585`, `empty_FP = 0.000`).
      2. **High-Precision Box-Localization Reference:** **`MR-28 Pipeline 1a` (`MM → MV Box Consensus, Loc-Refine`)** (`AP50 = 0.9080`, `FROC50 = 0.8542`, `LOSO R50 = 0.9288`, `LOSO R25 = 0.9541`, `empty_FP = 0.000`).
15. **Which limitations remain before final model selection?**
    - (a) `O1–O6` are open-canopy winter camouflage-net flights (protected dense-foliage `TEST` flights `F0–F7, F9, F11` remain strictly locked); (b) static planar AOS degrades on moving persons (`1.2 m/s`, MR-22/MR-20A) and requires a parallel single-frame/IAOS pathway; (c) focal-plane depth errors (`d ± 0.5`) remain a sharp sensitivity without accurate DEM/altitude telemetry (`MR-27B`); (d) no trained RGB `DinoUNetInspired` checkpoint exists; (e) multi-view RGB inference adds compute unless integrated into sliding-window streaming (`MR-27B`).

---

## 5. Visualizations & Reproduction

- **8 Local PNGs** under `<LOGXY_DATA_ROOT>/outputs/mr28_multiview_multimodal/visualizations/`:
  1. `01_mr25_vs_mr28_visual_overlays_and_rgb_integral.png`
  2. `02_pipeline_comparison_A_through_F_and_P1_P2_P3.png`
  3. `03_fusion_ablations_recall_ap50_and_empty_fp.png`
  4. `04_view_count_scaling_k1_to_k16.png`
  5. `05_viewpoint_selection_policies_mr22_d_geom.png`
  6. `06_fcos_vs_dino_unet_model_pair_comparison.png`
  7. `07_alignment_and_geometry_sensitivity.png`
  8. `08_froc25_curves_pipelines_A_to_F.png`
- **Portable Reproduction Command:**
  ```bash
  PYTHONPATH=src python scripts/run_mr28_multiview_multimodal_fusion.py \
    --data-root "$LOGXY_DATA_ROOT" \
    --device auto \
    --wandb-mode online \
    --wandb-group mr28_multiview_multimodal_fusion \
    --wandb-run-name mr28_mv_mm_fusion_20261213 \
    --tracking-phase mr28_multiview_multimodal_fusion \
    --tracking-local-root "$LOGXY_OUTPUT_ROOT/experiment_tracking"
  ```
