# LogXY Supervisor Final Model Selection Brief (Stages 11.1–11.12E)

- **Date:** 2026-12-24 | **Format:** Compact decision brief (no LaTeX, no manuscript prose)
- **Frozen Primary Winner (Unchanged):** `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` + `MR-25`
- **Workbook:** `LogXY_Publication_Benchmark_Stage11_12E.xlsx` (`129` sheets, `920f11bb...`) | **W&B:** `pyj4xjr2`
- **Locks:** Zero protected `TEST` access (`test1376`, `test.json`, AOS `F0–F7/F9/F11`, `POP test900`, `AIResQ`) · `14` prior workbooks & `9` ckpts SHA-256 verified · bibs `225/237`.

## 1. 8-Profile Recommended Winners (`≤ 0.425 FP/image`)

| Profile | Winner | Key Metrics | Budget | Caveat / Optional Alt |
|---|---|---|:---:|---|
| Standalone RGB | `YOLO11s train5000` (`holdout1200`) | `R50=0.9062, AP50=0.9027, FP50=0.3367` | PASS | `DINOvTree-B QT` (`eval200`): `FP50=0.2250` |
| Standalone Thermal | `LoRA MVR 3k` · `11.12C E4a` (`a64`) | `3k: R50=0.9983` · `E4a: R50=0.9733, FP50=0.2883` | PASS | `11.12C E7c`: `R50=0.9817, AP75=0.8556` |
| AOS Thermal MV | **`ViT-S 16C.7 + MR-25` [FROZEN]** | `FROC25=0.9948, R25m=0.9844, emp=0.0000` | PASS | `E10a SelAct`: `1.75×` faster (`89.5 ms`) |
| AOS RGB–T MV | `MR-28 B: LoRA FCOS + Th [P2b]` | `R25m=0.9896, AP50=0.5558, FP25=0.3333` | PASS | `+1 TP` vs `A` (NS); needs paired RGB |
| Maximum Recall | `MR-28 B P2b` (AOS) · `E7c` (IR) | `AOS 0.9896` · `IR R50=0.9817` | PASS | `E7c` requires 2-model inference |
| Maximum Loc | `11.12D Arm 3` (AOS) · `E7c` (IR) | `AOS AP50=0.6111, R50=0.7187, emp=0.0` | PASS | `P1a AP50=0.9080` **FAIL (`FP=0.467`)** |
| FP Reduction | `11.12B E6a/b` (IR) · `16C.7` (AOS) | `IR FP50=0.2200` · `E10 CTRL 0.1550` | PASS | Cross-modal strict-AND collapses `R25` |
| Cross-Dataset | **No universal winner** | `POP ZS FP50=0.61–4.57` · `CNX recal=0.315` | **FAIL** | Locked `AIResQ R50≤0.0288` |

## 2. Optional Promotion Candidates (Awaiting Author Approval)

- **`11.12D Arm 3` (`SAT→ViT-S` KD, `0` infer cost):** `AOS AP50 0.3143→0.6111` (`6/6, p_exact=0.03125, p_holm=0.0012–0.0016`), `IR R50=0.9617, frag=8`; trades `-4.69 pp` AOS `R25m`.
- **`11.12C E4a` (`WBF ViT-S+SAT`):** IR winner vs both `ViT-S` (`p_holm=0.0048–0.0060`) & `Web Ctrl` (`p_holm=0.0312`).
- **`11.12B E6a/b` (`50/50 Blend`):** IR `FP50 −0.0867 (p_holm=0.0032)`, `AP75 +4.06 pp`, POP ZS `FP50 2.90→1.51`.

## 3. Claims & Venue Readiness

- **Claims (`C01–C26`):** `11` confirmed · `11` trade-off · `4` downgraded (`C13–C16` remain dropped).
- **Venue Track:** **Plan B (Elsevier EAAI)** primary (`8T+10F`, `10–14` pp, full negative results `NEG-01..10`) · **Plan A (IEEE GRSL)** secondary (`3T+4F`, `≤5` pp).
- **Gate:** **Stopped before Stage 11.13** awaiting explicit approval to keep or update the frozen winner and begin submission.
