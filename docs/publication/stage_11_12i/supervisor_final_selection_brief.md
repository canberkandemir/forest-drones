# Supervisor Final Selection Brief — Stage 11.12I (No Prose)

- **Scope:** Stages `11.1–11.12H` consolidated (`39` master rows, `10` families, `9` profiles, `14` negative findings).
- **Status:** `COMPLETED_AWAITING_APPROVAL` | `frozen_winner_changed = false` | **Stop before Stage `11.13`.**
- **Workbook:** `LogXY_Publication_Benchmark_Stage11_12I.xlsx` (`165` sheets, SHA-256 `14ea8284f0f1...2c7e2`).
- **W&B:** [`orju0shv`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/orju0shv) (`online_ok`) | **Preserved:** `18` workbooks, `16` ckpts, bibs `225/237`, `5` TEST locks intact.

## 1. Decision Matrix (Explicit Approval Required Before Any Promotion)

| Candidate | Stage | Decision | Key Trade-off / Metric |
|---|---|---|---|
| `ViT-S/16 Web + Dino U-Net (16C.7, a64) + MR-25` | 16C.7 / 11.10 | `RETAIN_FROZEN_PRIMARY_WINNER` | `R25m=0.9844`, `FROC25=0.9948`, `FP=0.3333`, `emp=0.0`, `22.4 ms` |
| `11.12F E12a: Orig+Arm 3 [MV→Ref]` | 11.12F | `OPTIONAL_PROMOTION_AWAITING_APPROVAL` | Exact `R25m=0.9844`, `+20.09 pp R50`, `+0.2630 AP50`, `31.5 ms` |
| `11.12G E11a: E12a+RGB LoRA [Tri-Branch]` | 11.12G | `OPTIONAL_PROMOTION_AWAITING_APPROVAL` | `R25m=0.9844`, `R50=0.8554`, `AP50=0.7126`, `FP=0.3667`, `33.6 ms` |
| `11.12G E9a: Arm 3+RGB LoRA [P1 F→MV]` | 11.12G | `OPTIONAL_SPECIALIST_MAX_LOC` | `AP50=0.8630`, `AP75=0.1427`, `FP=0.4000`, `R25m=0.9479`, `57.4 ms` |
| `11.12D Arm 3: SAT→ViT-S KD (0-overhead)` | 11.12D | `OPTIONAL_SPECIALIST_0_OVERHEAD` | `0` extra cost; `AP50=0.6111` (6/6), `emp=0.0`, `R25m=0.9375` |
| `11.12C E4a: WBF ViT-S+ViT-L SAT (IR)` | 11.12C | `OPTIONAL_SPECIALIST_IR_RECALL` | IR `R50=0.9733`, `AP50=0.9566`, `FP50=0.2883` |
| `11.12B E6a/b: ViT-S+ConvNeXt 50/50 (IR)` | 11.12B | `OPTIONAL_SPECIALIST_IR_FP_CUT` | Lowest non-CTRL IR `FP50=0.2200`, `AP75=0.8344`, `F1=0.8790` |
| `11.12H E3: Arm 3+ConvNeXt 50/50 (IR/POP)` | 11.12H | `OPTIONAL_SPECIALIST_POP_ZS` | IR `FP50` `0.380→0.283`; best POP ZS vs `11.12B E2` (`p_holm=0.0012`) |

## 2. Primary Decisions Needed from Supervisor Before Stage 11.13

1. **Primary venue:** Confirm **Plan B (EAAI / ScienceDirect)** full paper vs. **Plan A (GRSL / IEEE)** 5-page letter.
2. **Winner promotion:** Keep `16C.7` frozen, or promote `11.12F E12a` (thermal-only) / `11.12G E11a` (multimodal).
3. **Blind `TEST` authorization:** Define single-shot evaluation protocol before unlocking `test1376`, `AOS F0–F7/F9/F11`, `POP protected_test900`, or `AIResQ`.
4. **Domain-shift / silhouette scope:** State explicitly that `OOD` shift (`POP/AIResQ`) and real pixel masks (`n=0`) remain open limitations.

## 3. Ready Artifacts

- **Master CSV:** `docs/publication/stage_11_12i/unified_master_benchmark_11_1_to_11_12h.csv`
- **Claims (`C01–C34`):** `docs/publication/stage_11_11/claim_traceability_matrix.csv` (`15` confirmed / `15` trade-off / `4` downgraded)
- **Negative findings (`NEG-01..NEG-14`):** `docs/publication/stage_11_12i/negative_results_and_limitations.csv`
- **6 Figures (300 DPI, monochrome-safe):** `outputs/stage11_12i_final_closure/figures/01_*.png` .. `06_*.png`
