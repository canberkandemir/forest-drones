# Stage 11.12E — Combined Architecture Benchmark and Final Publication Model Selection

- **Date:** 2026-12-24
- **Experiment ID:** `publication_stage_11_12e_combined_arch_benchmark_selection`
- **Status:** `COMPLETED_AWAITING_APPROVAL` (**frozen winner unchanged; stopped before Stage 11.13**)
- **Mode:** Pure CPU-only consolidation (`9.69 s`; **zero** retraining, **zero** new inference, **zero** architecture searches, **zero** fabricated metrics)
- **Live Online W&B Tracking:** [`pyj4xjr2`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pyj4xjr2) (group `publication_stage_11_12e_final_model_selection`, status `online_ok`)
- **Cumulative Workbook:** `LogXY_Publication_Benchmark_Stage11_12E.xlsx` (**129 sheets**, `SHA-256: 920f11bb01806b434a00e47cc2690c533c9e25e191db0bc2fbbb4a5077c4b317`; all **14 prior workbooks** verified byte-identically)
- **Integrity & Locks:** All **9 fixed checkpoints** SHA-256 verified on disk; bibliographies preserved (`225` internship / `237` publication); zero access to `ForestPersonsIR test1376`, `ForestPersons test.json`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, or `AIResQ_Benchmark.zip`. **`frozen_winner_changed = false`.**

---

## 1. Executive Decision

**Retain `DINOv3 ViT-S/16 Web + Dino U-Net (Phase 16C.7, min_area = 64)` (`2fede9b9...`) + canonical `MR-25` geometric consensus as the frozen primary thermal SAR winner.** No evaluated combination across Stages `11.12A–11.12D` surpasses frozen `16C.7` on primary unimodal thermal AOS recall (`R25m = 0.9844`, `R25M = 0.9750`, `FROC25@0.425 = 0.9948`) while holding `empty_FP = 0.0000`, `FP25 = 0.3333 ≤ 0.425`, and fast single-model inference (`33.64 ms/img`).

At the same time, Stages `11.12B–11.12D` produced **three statistically verified, budget-compliant specialist profiles** (plus `MR-28 B P2b` when calibrated RGB is available) that are recorded as **optional promotion candidates awaiting explicit researcher and supervisor sign-off**:
1. **`11.12D Arm 3` (`SAT-493M → ViT-S` FG-aware Feat+Sem KD, `0` inference overhead):** doubles strict AOS `AP50` (`0.3143 → 0.6111`, `6/6` scenes, `p_exact = 0.03125`, `p_holm = 0.0012–0.0016`), lifts `LOSO R50` to `0.7187`, keeps `empty_FP = 0.0000`, and restores IR `val600 R50 = 0.9617 / frag = 8`. Trade-off: `-4.69 pp` AOS `R25m` (`0.9375 vs 0.9844`).
2. **`11.12C E4a` (`WBF ViT-S + ViT-L SAT-493M`, `w = 0.40`):** beats both frozen `ViT-S` (`R50 +1.83 pp, p_holm = 0.0060; FP50 −0.0183, p_holm = 0.0048`) and matched `ViT-L Web` control (`+1.50 pp / −0.0150, p_holm = 0.0312`) on `IR val600` (`AP50 = 0.9566, AP75 = 0.8223`).
3. **`11.12B E6a/E6b` (`ViT-S + ConvNeXt-Tiny` 50/50 FP32 Prob Blend):** cuts `IR val600 FP50` `0.3067 → 0.2200` (`p_holm = 0.0032`), lifts `AP75` `0.7938 → 0.8344` and `F1@50` `0.8445 → 0.8790`, and cuts `POP dev200` zero-shot `FP50` `2.90 → 1.51` (`p_holm = 0.0020`).

---

## 2. Final Recommended Configuration Across All 8 Operational Profiles

*(Full machine-readable table in `docs/publication/stage_11_12e/category_winners_8_profiles.csv`; common reference budget `≤ 0.425 FP/image`.)*

| Category Profile | Primary Within-Budget Winner | Key Verified Metrics | `≤0.425` | Complementary / Caveat |
|---|---|---|:---:|---|
| **Standalone RGB** | `YOLO11s train5000` (`holdout1200`) | `R50=0.9062, AP50=0.9027, AP75=0.6247, FP50=0.3367` | PASS | `DINOvTree-B QT` on separate `eval200`: `FP50=0.2250` (`−0.1200` vs ViT-B). Exposed folders; weak aerial transfer. |
| **Standalone Thermal** | `LoRA Full-MVR FCOS 3000` (hist) · `11.12C E4a WBF` (`a64`) | `3k: R50=0.9983, FP50=0.3650` · `E4a: R50=0.9733, FP50=0.2883, AP75=0.8223` | PASS | `3k` FCOS weak on AOS; `E7c ProbMax SAT` hits `R50=0.9817, AP75=0.8556`. |
| **AOS Thermal Multi-View** | **`ViT-S/16 Web + Dino U-Net (16C.7, a64) + MR-25` [FROZEN]** | `FROC25=0.9948, R25m=0.9844, FP25=0.3333, emp=0.0000` | PASS | `11.12C E10a SelAct` `1.75×` faster (`89.5 ms`); `11.12D Arm 3` `AP50=0.6111` (`R25m=0.9375`). |
| **AOS RGB–Thermal Multi-View** | `MR-28 B: LoRA FCOS + Th [P2b Rescue]` | `FROC25=0.9948, R25m=0.9896, AP50=0.5558, FP25=0.3333` | PASS | Requires paired calibrated RGB; `+1 TP` vs thermal `A` (NS). `11.12A E DINOvTree` NS (`p_holm=1.0`). |
| **Maximum Recall** | `MR-28 B P2b` (AOS) · `11.12C E7c ProbMax SAT` (IR) | `AOS R25m=0.9896 (R25M=0.9883)` · `IR R50=0.9817 (R25=0.9950)` | PASS | Thermal-only AOS: `16C.7` (`0.9844 / 0.9750`). `E7c` uses 2 models. |
| **Maximum Localization** | `11.12D Arm 3` (0-overhead AOS) · `11.12C E7c` (IR `AP75`) | `AOS AP50=0.6111, R50=0.7187, FP25=0.3333` · `IR AP75=0.8556` | PASS | Diagnostic ceiling `MR-28 B P1a` reaches `AP50=0.9080` **but `FP25=0.4667` (FAIL)**. |
| **False-Positive Reduction** | `11.12B E6a/b Blend` (IR) · `16C.7` (AOS `emp=0.0`) | `IR FP50=0.2200` (`p_holm=0.0032`) · `E10 CTRL FP50=0.1550` | PASS | Cross-modal strict-AND collapses AOS recall (`0.9844 → 0.1615`). |
| **Cross-Dataset Generalization** | **No universal winner (shift unsolved)** | `POP ZS best F1: Arm 0=0.2140 (FP50=2.09)` · `CNX recal: R50=0.1771, FP50=0.3150` | **FAIL (ZS)** | Locked `AIResQ` historical `R50 ≤ 0.0288`; target-domain recalibration required. |

---

## 3. Unified Comparison Across All 7 Architecture Families

Key Pareto-frontier and reference rows extracted programmatically in `docs/publication/stage_11_12e/unified_architecture_comparison.csv` (`23` total systems):
- **AOS `40-vp` Pareto-optimal (`R25_micro` vs `AP50`, `≤0.425 FP`):**
  1. `MR-28 B: LoRA FCOS + Th [P2b WBF]` (`R25m=0.9896, AP50=0.5847, FP25=0.4000`, requires paired RGB)
  2. `11.12D Arm 3: SAT→ViT-S Feat+Sem KD` (`R25m=0.9375, AP50=0.6111, FP25=0.3333, emp=0.0000`, `0` inference overhead)
- **IR `val600` Pareto-optimal (`R50` vs `−FP50`, `≤0.425 FP`):**
  1. `11.12B E10 CTRL: Same-Modality Agree` (`R50=0.9567, FP50=0.1550`)
  2. `11.12C E4a: WBF ViT-S + SAT` (`R50=0.9733, FP50=0.2883`)
  3. `11.12C E7c: ProbMax ViT-S + SAT` (`R50=0.9817, FP50=0.3767`)
- **Single-model operational efficiency:** Frozen `ViT-S 16C.7` (`33.64 ms/img` AOS) and `11.12D Arm 3` (`33.64 ms/img` AOS) require **no second backbone** at inference; `11.12C E10a SelAct` cuts two-model `ViT-S+SAT` latency by **`1.75×`** (`89.5 vs 156.4 ms/img`).

---

## 4. Complete Negative Results & Scientific Limitations (`NEG-01` to `NEG-10`)

Full machine-readable table in `docs/publication/stage_11_12e/negative_results_and_tradeoffs.csv`:
1. **`NEG-01` (Stage 11.3):** `ViT-L/16 Web` scale confound hurts IR (`R50 0.9550 → 0.9300`) and collapses AOS (`AP50 = 0.0568`, `FP25 = 0.6333`).
2. **`NEG-02` (Stage 11.4):** `DINOvTree-B QT` is null on IR (`ΔR50 = 0.000, p_holm = 1.0`) and overshoots AOS budget (`FP25 = 0.5000, empty_FP = 0.2167`).
3. **`NEG-03` (Stages 11.5/11.12B):** `ConvNeXt-Tiny` lowers AOS `AP50` (`0.1141`); `E9b2` geom-mean triggers `empty_FP = 0.2500`; no CNX fusion beats `ViT-S` on AOS `R25/FP25`.
4. **`NEG-04` (Stages 11.6/11.7):** `ViT-S → ViT-S` KD fragments real IR bodies (`frag: 8 → 17 / 26`) and reduces IR/POP recall despite lifting synthetic `vis_BIoU`.
5. **`NEG-05` (Stage 11.8):** **Zero real-world pixel-level human silhouettes** exist locally across `IR val600`, `RGB val`, or `AOS 4024677`; all boundary claims are strictly Tier 2 synthetic (`MR-29`).
6. **`NEG-06` (Stage 11.9):** `cal100` HPO instability (`P(min_area < 64) = 59–68%` for `Arm 0/SAT/CNX`) and severe `POP`/`AIResQ` cross-dataset shift (`POP ZS FP50 = 0.61–4.57`; locked `AIResQ R50 ≤ 0.0288`).
7. **`NEG-07` (Stage 11.12A):** `DINOvTree` RGB–thermal fusion adds no AOS recall/FP gain (`p_holm = 1.0`) and strict cross-modal AND collapses recall (`0.9844 → 0.1615, p_holm = 0.0028`).
8. **`NEG-08` (Stage 11.12C):** `ViT-L SAT + ViT-S` ensembles do not surpass frozen `ViT-S` on AOS `R25/FP25` (`p_exact = 0.25–1.00`).
9. **`NEG-09` (Stage 11.12D):** `Arm 3` trades AOS `R25m` (`0.9375 vs 0.9844`) and Tier 2 synthetic `vis_BIoU` (`0.1462 vs 0.1975`); `Arm 4` shows substantial `O6 AP50` seed variance (`0.3173 ± 0.2271`).
10. **`NEG-10` (MR-28):** `B P1a Pre-MV` localization achieves `AP50 = 0.9080` **but violates the `0.425` FP budget** (`FP25 = 0.4667`).

---

## 5. Deliverables & Next Gate

- Structured CSV/JSON exports (`docs/publication/stage_11_12e/`): `8` CSVs + `stage_11_12e_summary.json` + `supervisor_final_selection_brief.md` + `manuscript_preparation_checklist.md`.
- Cumulative workbook: `LogXY_Publication_Benchmark_Stage11_12E.xlsx` (**129 sheets**, `8` new `S11_12E_*` tabs).
- Figures (all `6` visually inspected): `01_final_unified_architecture_diagram.png` through `06_consolidated_qualitative_prediction_panel.png`.
- Claim traceability (`C01–C26`): `11` confirmed / `11` trade-off / `4` downgraded (`C01–C16` counts preserved verbatim: `7/5/4`).

**Stopped before Stage 11.13 (Submission and Peer Review) awaiting explicit researcher and supervisor approval.**
