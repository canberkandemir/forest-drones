# Stage 11.12I — Final Publication Benchmark, Architecture Selection & Research Closure

**Experiment ID:** `publication_stage_11_12i_final_publication_closure`
**Date:** 2026-12-24
**Status:** `COMPLETED_AWAITING_APPROVAL` (pre-Stage `11.13` closure; **NO** manuscript submitted, **NO** promotion executed)
**Compute:** Pure CPU-only consolidation (`4.66 s`; **zero** new training, **zero** new inference, **zero** architecture searches)
**W&B Run:** [`orju0shv`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/orju0shv) (`publication_stage_11_12i_final_closure`, `online_ok`)
**Cumulative Workbook:** `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12I.xlsx` (`165` sheets, SHA-256 `14ea8284f0f1b6f4c89313199b12e094d5fe0b6c1f411689b89172b96992c7e2`)

---

## 1. Integrity & Preservation Guarantees

- **Zero training / zero inference / zero architecture search:** Every figure and table aggregates exclusively from verified archived CSV/JSON artifacts covering Stages `11.1–11.12H` (including `11.12E`).
- **Frozen primary winner unchanged (`frozen_winner_changed = false`):** `DINOv3 ViT-S/16 Web + Dino U-Net (Phase 16C.7, min_area=64)` + canonical `MR-25`.
- **18 preserved workbooks byte-identical:** `116-sheet` through `Stage 11.12H` verified via SHA-256 in `docs/publication/stage_11_12i/checkpoint_and_workbook_verification.csv`.
- **16 fixed checkpoints byte-identical:** `10` base/backbone/RGB checkpoints + `6` scene-disjoint `Arm 3` checkpoints (`O1–O6`).
- **Bibliographies unchanged:** `225` internship entries / `237` publication entries.
- **Protected `TEST` splits untouched:** `ForestPersons test.json`, `ForestPersonsIR test1376`, `AOS F0–F7/F9/F11`, `POP protected_test900.json`, and `AIResQ_Benchmark.zip`.
- **Stopped cleanly before Stage `11.13` (`next_stages_started = false`).**

---

## 2. Final 9-Profile Within-Budget Rankings (`≤ 0.425 FP/image`)

Different datasets, split protocols, training sizes (`400` vs. `3,000` vs. `5,000`), and micro/macro averaging conventions are kept strictly separate.

| # | Operational Profile | Primary Within-Budget Winner | Verified Key Metric | Budget | Runner-Up / Alternative | Caveat / Scope Note |
|---|---|---|---|---|---|---|
| 1 | Standalone RGB | YOLO11s `train5000` (`holdout1200`) | `R50=0.9062`, `AP50=0.9027`, `FP50=0.3367` | Yes | DINOvTree-B QT (`eval200`: `FP50=0.2250`, `AP50=0.6369`) | Separate splits; exposed folders; weak aerial transfer |
| 2 | Standalone Thermal | `11.12C E4a` WBF ViT-S+SAT (`a64`) | `R50=0.9733`, `AP50=0.9566`, `FP50=0.2883` | Yes | LoRA FCOS `train3000` (`R50=0.9983`, `FP=0.365`) \| Arm 3 | Different train sizes (`400` vs. `3,000`) kept separate |
| 3 | AOS Thermal Multi-View | ViT-S `16C.7` + `MR-25` **[FROZEN]** | `R25m=0.9844`, `FROC25=0.9948`, `emp=0.0` | Yes | `11.12F E12a` (`0.9844`/`0.5773`) \| `E10a` (`0.9896`/`0.4794`) | Frozen unchanged; `E12a`/`Arm 3` optional promo |
| 4 | AOS RGB–Thermal Multi-View | `11.12G E11a` (`E12a+LoRA P2b R`) | `R25m=0.9844`, `AP50=0.7126`, `FP25=0.3667` | Yes | `MR-28 E4` (`0.9896`/`0.5847`) \| `11.12G E9a` (`0.9479`/`0.8630`) | 3-pt Pareto; Slice A `emp=0.64–0.83` on 1-shot |
| 5 | Maximum Recall | `MR-28 E3/E4` & `11.12F E10a` (AOS) | AOS `R25m=0.9896` \| IR `E7c R50=0.9817` | Yes | `16C.7`, `11.12F E12a`, `11.12G E11a` (`0.9844`) | Thermal-only `E10a` matches RGB–T recall |
| 6 | Maximum Localization | `11.12G E9a` (`P1 F→MV`, AOS) | `AP50=0.8630`, `AP75=0.1427`, `FP25=0.4000` | Yes | `11.12F E9b` (`0.6597`) \| IR `11.12C E7c AP75=0.8556` | `MR-28 P1a` (`0.9080`) **FAILS** budget (`FP=0.4667`) |
| 7 | False-Positive Reduction | `11.12B E6a/b 50/50` (IR) \| `16C.7` (AOS) | IR `FP50=0.2200` \| AOS `emp_FP=0.0000` | Yes | `11.12B E10 CTRL` (`0.1550`) \| `11.12H E3` (`0.2833`) | Cross-modal AND collapses AOS `R25` (`0.13–0.16`) |
| 8 | Cross-Dataset Generalization | No universal winner (shift unsolved) | `POP ZS FP=0.61–4.57` \| `AIResQ R50≤0.029` | **No** | `11.12H E3` (best ZS `F1=0.2434`, `FP=1.26`) \| CNX recal | Only CNX recal meets `0.425` (`FP=0.315`, `R50=0.177`) |
| 9 | Computational Efficiency | ViT-S `16C.7` / `Arm 3` (`0-cost`, `22.4 ms`) | CNX `20.1 ms` \| `E12a 31.5 ms` \| `E11a 33.6 ms` | Yes | SelAct: `11.12C 1.75×` \| `11.12H 1.52× IR / 1.28× AOS` | Shared-BB saves vs. indep; CNX has no sharing |

---

## 3. Final Within-Budget Pareto Frontiers (`10` Points)

No universal winner is forced; complementary operating points span three explicit frontiers:

1. **AOS Thermal-Only (`R25_micro` vs. `AP50`, `empty_FP=0.0`):**
   - `11.12F E10a NMS [MV→F]` (`0.9896`, `0.4794`)
   - `11.12F E12a [MV→Ref]` (`0.9844`, `0.5773`)
   - `11.12F E9b Prob Max→MV` (`0.9531`, `0.6597`)
2. **AOS Multimodal RGB–Thermal (`R25_micro` vs. `AP50`, `empty_FP=0.0`):**
   - `MR-28 E4 WBF` (`0.9896`, `0.5847`)
   - `11.12G E11a Tri-Branch` (`0.9844`, `0.7126`)
   - `11.12G E9a [P1 F→MV]` (`0.9479`, `0.8630`)
3. **ForestPersonsIR `val600` (`R50` vs. `FP50/image`, matched `a64`, `thr=0.99`):**
   - `11.12B E10 CTRL` (`0.9567`, `0.1550`, diagnostic agreement control)
   - `11.12H E3 Arm3+CNX 50/50` (`0.9583`, `0.2833`)
   - `11.12C E4a WBF ViT-S+SAT` (`0.9733`, `0.2883`)
   - `11.12C E7c ProbMax ViT-S+SAT` (`0.9817`, `0.3767`)

---

## 4. Statistical Evidence Tiers (`16` Curated Holm/Exact Contrasts)

Every contrast explicitly accounts for repeated dev-set exposure (`B=5,000` paired bootstrap, Holm–Bonferroni correction, and exact sign-flip test when `n=6` scenes):

- **Tier A — Holm & exact significant (`exploratory_dev`, `12/16`):** Includes `11.9 Pseudo−Box` (`ΔR25=+0.5752, p_holm=0.0032, p_exact=0.03125`), `11.9 ViT-L SAT−Web` (`ΔR50=+0.0433, p_holm=0.0096`), `11.12A CTRL_strict_and` (`ΔR25=−0.7669, p_holm=0.0028`), `11.12B E6a` (`ΔFP50=−0.0867, p_holm=0.0032`), `11.12C E4a` (`ΔR50=+0.0183, p_holm=0.0060`), `11.12D Arm3−Arm0` (`ΔAP50=+0.3873, p_holm=0.0012, p_exact=0.03125`), `11.12D Arm3−Arm6` (`ΔFP50=−0.1183, p_holm=0.0016`), `11.12F E12a−E2` (`vp ΔR25=+0.0494, p_holm=0.0012`), `11.12G E5−E3` (`ΔAP50=+0.1810, p_holm=0.0016, p_exact=0.03125`), `11.12H E3−Arm3` (`ΔFP50=−0.0967, p_holm=0.0028`), `11.12H E3−11.12B E2` (`ΔFP50=+0.0633, p_holm=0.0016`), `11.12H E11a−Arm3` (`ΔAP50=−0.1603, p_holm=0.0024, p_exact=0.03125`).
- **Tier B — Bootstrap Holm significant, exact sign-flip NS (`n=6`, `2/16`):** `11.12F E12a Nested−E1` (`ΔAP50=+0.2688, p_holm=0.0044, p_exact=0.0625`) and `11.12G E11a−MR-28 E3` (`ΔAP50=+0.1661, p_holm=0.0016, p_exact=0.0625`).
- **Tier C — Non-significant after Holm (`2/16`):** `11.12C E8b Prob50−ViT-S` (`ΔAP50=+0.0111, p_holm=1.0`) and `11.12H E9 CTRL−Arm3` (`ΔR50=−0.0100, p_holm=0.2212`).

---

## 5. Negative Findings (`NEG-01..NEG-14`) & Structural Limitations

Full registry in `docs/publication/stage_11_12i/negative_results_and_limitations.csv`. Key closure constraints (`NEG-14`):
1. **Unresolved cross-dataset domain shift:** `POP dev200 ZS` yields `FP50=0.61–4.57/img`; locked `AIResQ` baseline `R50≤0.0288`. Only recalibrated ConvNeXt-Tiny fits `≤0.425` (`FP50=0.315, R50=0.177`).
2. **Limited independent AOS scenes (`n=6`):** `O1–O6` impose a minimum two-sided exact sign-flip p-value of `0.03125`; repeated inspection across stages requires framing claims as exploratory dev evidence.
3. **Zero real pixel-level silhouettes:** Tier 1 real masks = `0`; all boundary-IoU claims remain strictly scoped to Tier 2 synthetic `MR-29` silhouettes.
4. **Protected `TEST` splits locked:** Five test partitions remain unexamined pending an explicit Stage `11.13` blind-evaluation protocol.

---

## 6. Generated Artifacts & Figures

- **9 CSVs + summary JSON:** `docs/publication/stage_11_12i/`
- **6 visually verified monochrome-safe 300-DPI figures:** `outputs/stage11_12i_final_closure/figures/01_final_architecture_evolution_and_profiles.png` through `06_unresolved_limits_and_9profile_matrix.png`.
- **165-sheet cumulative workbook:** `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12I.xlsx` (`S11_12I_Verif_Chain`, `S11_12I_Master_Matrix`, `S11_12I_9Profile_Winners`, `S11_12I_Pareto_Frontiers`, `S11_12I_Evidence_Tiers`, `S11_12I_Neg_And_Limits`, `S11_12I_Artifact_Index`, `S11_12I_Decision_Matrix`, `S11_12I_Pub_Tables`).
- **Companion docs:** [supervisor_final_selection_brief.md](stage_11_12i/supervisor_final_selection_brief.md), [manuscript_preparation_checklist.md](stage_11_12i/manuscript_preparation_checklist.md).
