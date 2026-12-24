# Stage 11.12G — SAT-Distilled Thermal and RGB LoRA FCOS Geometric Multi-View Fusion

- **Status:** `COMPLETED_AWAITING_APPROVAL` (stopped before Stage `11.12H`–`11.12I` and `11.13`)
- **Date:** 2026-12-24
- **Execution:** Apple M4 MPS FP32 (`68.06 s`, **zero retraining**, strict out-of-fold Arm 3 checkpoints on **both** datasets)
- **Live W&B Run:** [`nvznbekn`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/nvznbekn) (`online_ok`, `project=logxy`, `group=publication_stage_11_12g_sat_rgb_lora_fusion`)
- **Cumulative Workbook:** `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12G.xlsx` (**`147` sheets**, SHA-256: `7a999369e49eff8a287a9c7dfd1348c1551a8b1045479f83ab75a206cb4bbb67`)
- **Frozen Winner Preserved:** **`frozen_winner_changed = false`** — `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` + canonical `MR-25` remains unchanged pending explicit author approval.

---

## 1. Provenance, Registration Audit & Guardrails

- **9 Fixed Checkpoints Verified (SHA-256):**
  - `facebook/dinov3-vits16-pretrain-lvd1689m`: `4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d`
  - **Model A (Original ViT-S 16C.7):** `2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161`
  - **Model B (Stage 11.12D Arm 3 strict OOF `O1–O6`):** `O1: fc9ed5f2...`, `O2: c8c380a6...`, `O3: 278b2670...`, `O4: 8d25c900...`, `O5: af7b4875...`, `O6: d47ad491...` (also rep for empty `F8/F10`).
  - **Model C (RGB LoRA Full-MVR FCOS):** `67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400`
  - **Model D (RGB Frozen Full-MVR FCOS control):** `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796`
- **Zero Lock Breach & Preservation:** All `16` prior workbooks verified byte-identically; bibliographies unchanged (`225/237`); zero access to `ForestPersons test.json`, `ForestPersonsIR test1376`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, or `AIResQ_Benchmark.zip`; zero unpaired ForestPersons RGB+IR mixing.
- **Registration & Pairing Verified (`4/4`):** `564/564` `H_th_to_rgb` raw views (`K_rect 512×512`), `40/40` matched RGB integrals, `564/564` thermal FP32 exact alignment (`0.0 px`, `r=0.7898, FG Dice=0.7149`), and `432/432` identical YOLO labels on separate Dataset A (`Zenodo 6382373` Slice A).
- **Exact Baseline Reproduction:** `E1` (`R25m=0.9844, AP50=0.3143`), `E2` (`R25m=0.9375, AP50=0.6111`), `E3 MR-28 Rescue` (`R25m=0.9896, AP50=0.5558, FP25=0.3333`), `E4 MR-28 WBF` (`R25m=0.9896, AP50=0.5847, FP25=0.4000`).

---

## 2. Headline Results — Zenodo 4024677 (`40` non-TEST vps, Strict 6-Fold OOF LOSO)

| System | Order | R25 micro | R25 macro | R50 | R75 | AP | AP50 | AP75 | FROC50 | FP25 | Emp FP | Budget | Pareto |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `E1: Orig ViT-S MR-25` | Single | `0.9844` | `0.9750` | `0.5513` | `0.0000` | `0.0431` | `0.3143` | `0.0000` | `0.0885` | `0.3333` | `0.0` | PASS | — |
| `E2: Arm 3 OOF MR-25` | Single | `0.9375` | `0.9273` | `0.7187` | `0.0208` | `0.1071` | `0.6111` | `0.0022` | `0.3698` | `0.3333` | `0.0` | PASS | — |
| `E3: Orig+LoRA [P2b Rescue]` | MV→MM | **`0.9896`** | **`0.9883`** | `0.7297` | `0.0000` | `0.1463` | `0.5558` | `0.0197` | `0.2865` | `0.3333` | `0.0` | PASS | — |
| **`E4: Orig+LoRA [P2b WBF]`** | MV→MM | **`0.9896`** | **`0.9883`** | `0.7331` | `0.0000` | `0.1659` | `0.5847` | `0.0430` | `0.3646` | `0.4000` | `0.0` | PASS | **★** |
| `E5: Arm3+LoRA [P2b Rescue]` | MV→MM | `0.9323` | `0.9189` | `0.7977` | `0.0000` | `0.2001` | `0.7377` | `0.0494` | `0.5885` | `0.3333` | `0.0` | PASS | — |
| `E6: Arm3+LoRA [P2b WBF]` | MV→MM | `0.9427` | `0.9356` | `0.7985` | `0.0000` | `0.2051` | `0.7347` | `0.0562` | `0.5833` | `0.3333` | `0.0` | PASS | — |
| `E7a: Arm3+LoRA [P2b LocRef]` | MV→MM | `0.9167` | `0.9023` | `0.6391` | `0.0833` | `0.0976` | `0.4495` | `0.0076` | `0.1667` | `0.4667` | `0.0` | **FAIL** | — |
| `E7b: Arm3+LoRA [P1 LocRef]` | MM→MV | `0.9271` | `0.9156` | `0.8287` | `0.2135` | `0.2419` | `0.7810` | `0.0528` | `0.7031` | `0.5000` | `0.0` | **FAIL** | — |
| `E7ref: Orig+LoRA [P1 LocRef]` | MM→MV | `0.9583` | `0.9541` | `0.9288` | `0.2552` | `0.2566` | `0.9080` | `0.0710` | `0.8542` | `0.4667` | `0.0` | **FAIL** | — |
| `E8a/b: Arm3+Frozen [R / WBF]` | MV→MM | `0.9323/0.9427` | `0.9189/0.9356` | `0.7847/0.7998` | `0.0000` | `0.1986/0.2095` | `0.7234/0.7457` | `0.0388/0.0458` | `0.6354/0.6198` | `0.3333` | `0.0` | PASS | — |
| **`E9a [P1 F→MV]: Arm3+LoRA R`** | **MM→MV** | `0.9479` | `0.9432` | **`0.8734`** | **`0.2969`** | **`0.3192`** | **`0.8630`** | **`0.1427`** | **`0.8177`** | `0.4000` | `0.0` | **PASS** | **★** |
| `E9b [P1 F→MV]: Arm3+LoRA WBF` | MM→MV | `0.1875` | `0.2059` | `0.1683` | `0.0000` | `0.2546` | `0.6952` | `0.0720` | `0.0990` | `0.6000` | `0.0` | **FAIL** | — |
| `E9c [P1 F→MV]: Orig+LoRA R` | MM→MV | `0.9792` | `0.9767` | `0.9040` | `0.2656` | `0.2715` | `0.8404` | `0.0810` | `0.7813` | `0.4333` | `0.0` | **FAIL** | — |
| `E10a/b [P2a MV]: Arm3+LoRA` | MV→MM | `0.9271/0.9219` | `0.9106/0.9023` | `0.7917/0.7834` | `0.0000` | `0.2059/0.2235` | `0.7392/0.7497` | `0.0446/0.0572` | `0.5990/0.6354` | `0.3333` | `0.0` | PASS | — |
| **`E11a: E12a+LoRA [P2b Rescue]`** | **Tri-Branch** | **`0.9844`** | **`0.9849`** | **`0.8554`** | `0.0000` | `0.1854` | **`0.7126`** | `0.0483` | `0.4479` | **`0.3667`** | **`0.0`** | **PASS** | **★** |
| `E11b: E12a+LoRA [P2b WBF]` | Tri-Branch | `0.9792` | `0.9816` | `0.8445` | `0.0000` | `0.1923` | `0.6994` | `0.0508` | `0.4792` | `0.4667` | `0.0` | **FAIL** | — |
| `E11d: E12a+Frozen [P2b R]` | Tri-Branch | `0.9844` | `0.9849` | `0.8348` | `0.0000` | `0.1831` | `0.6859` | `0.0342` | `0.4219` | `0.3667` | `0.0` | PASS | — |
| `CTRL: Strict AND (Arm3∧LoRA)` | CTRL | `0.1302` | `0.1545` | `0.1353` | `0.0000` | `0.0332` | `0.1183` | `0.0120` | `0.1146` | `0.6000` | `0.0` | **FAIL** | — |

---

## 3. Objective Answers to the Three Main Research Questions

1. **Does SAT distillation improve multimodal localization?**
   - **Yes under matched `P2b` and `P2a` rules:** `E5−E3` **`+0.1819 AP50`** (`6/0/0, p_exact=0.03125, p_holm=0.0016`), `E6−E4` **`+0.1500 AP50`** (`6/0/0, p_exact=0.03125, p_holm=0.0016`), and `E10a−E10c` **`+0.1973 AP50`** (`6/0/0, p_exact=0.03125, p_holm=0.0012`).
   - **No under `P1 Pre-MV LocRef`:** `E7b−E7ref` drops `−0.1270 AP50` (`1/0/5, p_holm=0.0012`), because pre-MV refinement already tightens Original ViT-S boxes (`E7ref=0.9080`, over budget at `0.4667`).
2. **Can RGB rescue recover recall lost through distillation?**
   - **No on standalone Arm 3:** `E5 (0.9323)` vs `E2 (0.9375)` loses `1` TP (`p_holm=1.0`, NS).
   - **Yes when combined with Original ViT-S recall-preserving candidates (`E11a = E12a + LoRA`):** restores **`R25m=0.9844 / R25M=0.9849`** (`+5.21 pp` vs `E5`, `+5.77 pp` scene `p_holm=0.0240` / `+5.61 pp` vp `p_holm=0.0060` vs `E2`).
3. **Can the combined pipeline beat both MR-28 and distilled thermal-only Arm 3 within `≤ 0.425 FP/image`?**
   - **Yes on the new 3-point budget-compliant Pareto frontier (`empty_FP = 0.0000`):**
     - **`E11a`** (`R25m=0.9844, R50=0.8554, AP50=0.7126, FP25=0.3667`) beats **both** `E3 MR-28` (`+0.1568 AP50, 5/1/0, p_holm=0.0016`) and `E2 Arm 3` (`+0.1015 AP50, p_holm=0.0132`; `+5.77 pp` scene `R25, p_holm=0.0240`), with only `−0.0052` `R25m` vs `E3` (NS, `p_holm=1.0`).
     - **`E9a [P1 F→MV]`** achieves the **highest budget-compliant localization ever recorded in LogXY**: **`AP=0.3192, AP50=0.8630, AP75=0.1427, R50=0.8734, R75=0.2969, FROC50=0.8177, FP25=0.4000, empty_FP=0.0000`** (`R25m=0.9479`).
     - **`E4 MR-28 WBF`** retains the highest recall corner (`R25m=0.9896, AP50=0.5847, FP25=0.4000`).
   - **LoRA vs Frozen RGB FCOS control:** Differences are small and NS (`E5−E8a AP50 +0.0143, p_holm=0.508`; `E11a−E11d +0.0267, p_holm=0.508`).

---

## 4. Separate Dataset A (`Zenodo 6382373` Slice A, `432` Integral Pairs)

Strict OOF Arm 3 (`scene s → fold s`, `F8/F10 → O6`) under 6-fold LOSO confirms the same localization advantage on single-shot integral pairs:
- `E1 Orig`: `R25m=0.6058, AP50=0.2952, FP25=0.2531, emp=0.8318`
- `E2 Arm 3`: `R25m=0.6856, AP50=0.4655, FP25=0.3580, emp=0.6528`
- `E3 Orig+LoRA [R]`: `R25m=0.6186, AP50=0.5213, FP25=0.2531, emp=0.8333`
- **`E5 Arm3+LoRA [R]`**: **`R25m=0.6825, R50=0.5556, AP50=0.5783, FP25=0.3735, emp=0.6420`**
- **`E11a E12a+LoRA [R]`**: `R25m=0.6071, R50=0.5128, AP50=0.5978, FP25=0.2778, emp=0.8179`
- `E6/E11b WBF` & `CTRL Strict AND` exceed `0.425` (`FP25=0.432–0.472`). Empty-forest FP stays high on single un-consensus integrals (`0.32–0.83`), underscoring the necessity of multi-view geometric consensus.

---

## 5. Honest Compute Overhead, Negative Findings & Limitations

- **Per-View Latency (M4 MPS FP32, never zero):** `E1/E2` single thermal `22.39 ms` (`24.5M`) · `E3–E6/E8 P2b` amortized RGB `/16` `24.57 ms` (`+9.8%`, `48.0M`) · **`E11a` shared-BB dual thermal + amortized RGB `33.64 ms` (`+50.3%`, `50.9M`)** · `E11a` independent 3-model `47.05 ms` (`+110.2%`, `72.5M`) · `E7b/E9 P1` per-view RGB `57.39 ms` (`+156.3%`).
- **Negative Findings:** `E9b [P1 WBF]` collapses (`R25m=0.1875, −156` TPs) due to score dilution below the consensus floor; `CTRL Strict AND` collapses (`R25m=0.1302, FP25=0.6000`); `E7a/b/E8c/E9c/E11b/E11c` exceed `FP25=0.425`; RGB rescue alone cannot recover standalone Arm 3 recall (`E5=0.9323`).
- **Exploratory Caveat:** All `114` paired tests (`37` Holm-significant at `α=0.05`) reuse non-TEST development partitions (`n=6` AOS scenes, `30` vps); treat as exploratory. Exact two-sided sign-flip floor on `n=6` is `p=0.03125` (`6/6` wins).
- **Artifacts:** `docs/publication/stage_11_12g/` (`9` CSVs + JSON), `8/8` visually verified PNGs under `outputs/stage11_12g_sat_rgb_lora_fusion/figures/` (Fig 02 zoomed & regenerated overlap-free).
- **Decision:** **`frozen_winner_changed = false`**. Do **not** auto-promote; **`E11a`** (`0.9844/0.7126/0.3667`) and **`E9a`** (`0.9479/0.8630/0.4000`) are strong optional multimodal promotion candidates. **Stopped before Stage `11.12H`–`11.12I` and `11.13`.**
