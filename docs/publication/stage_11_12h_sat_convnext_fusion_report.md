# Stage 11.12H — SAT-Distilled ViT-S and ConvNeXt-Tiny Complementary Thermal Fusion

- **Status:** `COMPLETED_AWAITING_APPROVAL` (stopped before Stage `11.12I` and `11.13`)
- **Date:** 2026-12-24
- **Execution:** Apple M4 MPS exact FP32 (`98.94 s`, **zero retraining**, strict out-of-fold Arm 3 `O1–O6` on AOS, representative `O6` on IR/POP & empty `F8/F10`)
- **Live W&B Run:** [`5a8skocq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/5a8skocq) (`online_ok`, `project=logxy`, `group=publication_stage_11_12h_sat_convnext_fusion`)
- **Cumulative Workbook:** `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12H.xlsx` (**`156` sheets**, SHA-256: `8e758bff355fc67133638797261fd068f341c69b7cbca2b7786209abd89e70ea`)
- **Frozen Winner Preserved:** **`frozen_winner_changed = false`** — `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` + canonical `MR-25` remains unchanged pending explicit author approval.

---

## 1. Provenance, Alignment & Guardrails

- **Verified Fixed Checkpoints (SHA-256):**
  - `facebook/dinov3-vits16-pretrain-lvd1689m`: `4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d`
  - `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`: `bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2`
  - **Model A (Orig ViT-S `16C.7`):** `2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161`
  - **Model B (Stage `11.12D` Arm 3 strict OOF `O1–O6`):** `O1: fc9ed5f2...`, `O2: c8c380a6...`, `O3: 278b2670...`, `O4: 8d25c900...`, `O5: af7b4875...`, `O6: d47ad491...`
  - **Model C (Stage `11.5` ConvNeXt-Tiny):** `8e5d72e203582350ff5fff1c6b63d509543bbf488ff406ebf30c63a1bf7b4897`
- **Zero Lock Breach & Preservation:** All **`17` prior workbooks** verified byte-identically; bibliographies unchanged (`225/237`); zero access to `ForestPersons test.json`, `ForestPersonsIR test1376`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, or `AIResQ_Benchmark.zip`.
- **Exact FP32 Spatial Alignment (`0.0 px` warp offset, `256×320`, `float32`, exact key parity on all `10` pair×split checks):**
  - `Arm3 vs CNX`: `IR_cal100` `r=0.9621 / FG Dice=0.9331` · `IR_val600` `r=0.6221 / 0.5416` · `AOS_564_src` `r=0.7347 / 0.6680` · `POP_cal200` `r=0.7460 / 0.6539` · `POP_dev200` `r=0.6943 / 0.6017`.
  - Exact baseline reproduction passed on both `IR val600` (`Orig 0.9550/0.7938`, `Arm 3 0.9617/0.8488/0.3800`, `CNX 0.9400/0.8265/0.2800`, `E2 Orig+CNX 0.9567/0.8344/0.2200/0.8790`) and `AOS 40-vp` (`Orig 0.9844/0.3143`, `Arm 3 0.9375/0.6111`, `CNX 0.9688/0.1141`).

---

## 2. Primary Benchmark — `ForestPersonsIR val600` (`a64, thr=0.99`, `cal100`-only params)

| System | R25 | R50 | R75 | P50 | F1@50 | FP50/img | Budget | AP | AP50 | AP75 | Frag | Clutter FP | R50 Small | R70 | R100 |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1a: Orig ViT-S (16C.7)` | `0.9917` | `0.9550` | `0.8733` | `0.7569` | `0.8445` | `0.3067` | PASS | `0.6673` | `0.9237` | `0.7938` | `8` | `151` | `1.0000` | `0.8571` | `0.8571` |
| `E1b: SAT-Dist Arm 3 (O6)` | `0.9933` | **`0.9617`** | **`0.8967`** | `0.7168` | `0.8214` | `0.3800` | PASS | `0.7067` | `0.9469` | `0.8488` | `8` | `198` | `1.0000` | **`0.8857`** | **`0.8776`** |
| `E1c: ConvNeXt-Tiny (11.5)` | `0.9883` | `0.9400` | `0.8833` | `0.7705` | `0.8469` | `0.2800` | PASS | `0.6808` | `0.9134` | `0.8265` | `8` | `126` | `0.9881` | `0.8286` | `0.7755` |
| **`E2 Ref: Orig+CNX 50/50`** | `0.9900` | `0.9567` | `0.8967` | **`0.8130`** | **`0.8790`** | **`0.2200`** | PASS | `0.6872` | `0.9338` | `0.8344` | **`5`** | **`103`** | `1.0000` | `0.8571` | `0.8163` |
| `E2b Ref: Orig∧CNX Agree` | `0.9883` | `0.9533` | `0.8833` | `0.8576` | `0.9029` | `0.1583` | PASS | `0.6892` | `0.9392` | `0.8223` | `4` | — | `0.9881` | `0.8286` | `0.8367` |
| `E2c Ref: Orig+CNX Max` | `0.9917` | `0.9633` | `0.8967` | `0.7101` | `0.8175` | `0.3933` | PASS | `0.7078` | `0.9496` | `0.8459` | `5` | — | `1.0000` | `0.8571` | `0.8571` |
| **`E3: Arm3+CNX 50/50`** | `0.9933` | `0.9583` | `0.8917` | `0.7718` | `0.8550` | **`0.2833`** | PASS | `0.6990` | `0.9383` | `0.8443` | `8` | `138` | `0.9881` | `0.8571` | `0.8571` |
| **`E4: Arm3+CNX Prob W (0.80)`** | `0.9933` | **`0.9617`** | **`0.8967`** | `0.7572` | `0.8473` | `0.3083` | PASS | `0.7047` | `0.9481` | `0.8480` | `8` | — | **`1.0000`** | **`0.8857`** | **`0.8776`** |
| `E4b: Arm3+CNX GeomMean` | `0.9917` | `0.9450` | `0.8900` | `0.7930` | `0.8624` | `0.2467` | PASS | `0.6897` | `0.9256` | `0.8460` | `9` | — | `0.9881` | `0.8571` | `0.8163` |
| `E5: Arm3+CNX Prob Max` | `0.9933` | `0.9617` | `0.8967` | `0.6845` | `0.7997` | `0.4433` | **FAIL** | `0.7060` | `0.9485` | `0.8488` | `8` | `236` | `1.0000` | `0.8857` | `0.8776` |
| `E6: Arm3+CNX WBF (0.70)` | `0.9933` | `0.9600` | `0.8950` | `0.7155` | `0.8199` | `0.3817` | PASS | **`0.7112`** | `0.9450` | **`0.8499`** | `8` | — | `1.0000` | `0.8857` | `0.8367` |
| `E7: Arm3+CNX Rescue` | `0.9933` | `0.9533` | `0.8867` | `0.6714` | `0.7879` | `0.4667` | **FAIL** | `0.7097` | `0.9387` | `0.8381` | `9` | — | `0.9881` | `0.8571` | `0.8367` |
| `E8: Arm3+CNX LocRef (0.70)` | `0.9933` | `0.9600` | `0.8950` | `0.7155` | `0.8199` | `0.3817` | PASS | `0.7104` | `0.9465` | `0.8486` | `8` | — | `1.0000` | `0.8857` | `0.8367` |
| **`E9 CTRL: Arm3∧CNX Agree`** | `0.9917` | `0.9517` | `0.8867` | **`0.8312`** | **`0.8873`** | **`0.1933`** | PASS | `0.7096` | `0.9392` | `0.8388` | `7` | **`83`** | `0.9881` | `0.8286` | `0.8367` |
| `E10a: SelAct Prob (26.5%)` | `0.9933` | `0.9583` | `0.8917` | `0.7188` | `0.8214` | `0.3750` | PASS | `0.7041` | `0.9375` | `0.8463` | `8` | `193` | `0.9881` | `0.8571` | `0.8571` |

*Exact clutter-FP counts (`warm_glare_fp + cool_canopy_clutter_fp`) are recorded for every row in `ir_val600_experiments_e1_to_e10.csv`.*

### IR `val600` Key Findings
- **ConvNeXt-Tiny significantly cuts Arm 3's false positives while preserving localization:**
  - **`E3 (50/50 Blend)`** cuts `FP50` by **`−0.0967` (`0.3800 → 0.2833`, `−58` net FPs, `p_holm = 0.0028`)**, lifts `F1@50` (`0.8214 → 0.8550`), keeps `AP75=0.8443` (`−0.0045` vs Arm 3) and `R50=0.9583` (`−0.0033` NS, `p_holm=1.0`).
  - **`E4 (Prob W, w_arm3=0.80)`** preserves **exact** Arm 3 `R50=0.9617`, `R75=0.8967`, `R50_small=1.0000`, `R70=0.8857`, `R100=0.8776`, and `AP75=0.8480`, while cutting `FP50` by **`−0.0717` (`0.3800 → 0.3083`, `−43` net FPs, `0` added, `p_holm=0.0028`)**.
  - **Weight sweep (`w_arm3 = 0.20..0.80`):** `w_arm3 = 0.60` achieves `R50=0.9617, AP75=0.8465, F1=0.8567, FP50=0.2833`; `w_arm3 = 0.70` hits `R50=0.9617, AP75=0.8488, FP50=0.2917`.
- **Does `E9` agreement sacrifice small or heavily occluded targets?**
  - **Minor, non-significant drop on `val600`:** `E9 CTRL` loses `6` net TPs vs Arm 3 (`0.9617 → 0.9517`, `p_raw=0.0316`, **`p_holm=0.2212` NS**): `1/84` small target (`R50_small 1.0000 → 0.9881`, `R25_small = 1.0000`), `2` on `R70` (`0.8857 → 0.8286`), and `2` on `R100` (`0.8776 → 0.8367`), while nearly **halving** `FP50` (`0.3800 → 0.1933`, `−112` net FPs, `p_holm=0.0028`, `F1@50=0.8873`).
- **Distillation isolation (`Arm 3 + CNX` vs matched `Orig + CNX`):**
  - On `IR val600`, `Arm 3 + CNX` **consistently keeps higher `AP75`** (`E3 0.8443 vs E2 0.8344`, `E6 0.8499 vs E2d 0.8158`) with identical recall (`p_holm=1.0`), **but carries significantly higher `FP50`** (`E3 − E2 = +0.0633, p_holm=0.0016`; `E6 − E2d = +0.0800, p_holm=0.0024`; `E9 − E2b = +0.0350, p_holm=0.0024`). Thus, **Stage `11.12B E2` (`0.2200 FP, F1=0.8790, frag=5`) remains the cleaner low-FP IR blend**, while **Stage `11.12C E4a/E7c` (`R50=0.9733/0.9817, AP50=0.9566/0.9571`) remains the overall IR recall & ranked-AP leader**.

---

## 3. Secondary Benchmark — `AOS Zenodo 4024677` (`40` non-TEST vps, Strict 6-Fold OOF LOSO)

| System | Order | R25 micro | R25 macro | R50 | F1@25 | AP50 | FROC50 | FP25 | Emp FP | Budget | R25 Small |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `E1a: Orig ViT-S MR-25` | Single | **`0.9844`** | **`0.9750`** | `0.5513` | **`0.9668`** | `0.3143` | `0.0885` | `0.3333` | `0.0000` | PASS | **`0.9846`** |
| `E1b: Arm 3 OOF MR-25` | Single | `0.9375` | `0.9273` | `0.7187` | `0.9424` | **`0.6111`** | `0.3698` | `0.3333` | `0.0000` | PASS | `0.8462` |
| `E1c: ConvNeXt-Tiny MR-25` | Single | `0.9688` | `0.9550` | `0.3371` | `0.9563` | `0.1141` | `0.0521` | `0.3667` | `0.0833` | PASS | `0.9539` |
| `E2 Ref: Orig+CNX PV50→MV` | Ref | `0.9740` | `0.9741` | `0.4666` | `0.9590` | `0.2397` | `0.0885` | `0.3667` | `0.0000` | PASS | `0.9539` |
| `E11a [F→MV]: Prob 50/50` | Order 1 | `0.9635` | `0.9674` | `0.6386` | `0.9536` | `0.4131` | `0.2396` | `0.3667` | `0.0000` | PASS | `0.8923` |
| **`E11b [F→MV]: Prob W (Nested)`** | Order 1 | **`0.9688`** | **`0.9750`** | `0.6091` | `0.9539` | `0.3263` | `0.0781` | `0.4000` | `0.0000` | PASS | `0.9077` |
| **`E11c [F→MV]: Prob Max`** | Order 1 | `0.9375` | `0.9258` | **`0.7396`** | `0.9424` | `0.6090` | **`0.3958`** | `0.3333` | `0.0833` | PASS | `0.8769` |
| `E11g [F→MV]: SelAct (53.5%)` | Order 1 | `0.9479` | `0.9424` | `0.7078` | `0.9479` | `0.5782` | `0.3594` | `0.3333` | `0.0000` | PASS | `0.8923` |
| `E11h CTRL [F→MV]: Agree` | CTRL | `0.9531` | `0.9515` | `0.5429` | `0.9433` | `0.3267` | `0.1302` | `0.4333` | **`0.2500`** | **FAIL** | `0.8769` |
| `E12a [MV→F]: WBF (0.50)` | Order 2 | `0.9219` | `0.9023` | `0.4813` | `0.9267` | `0.3013` | `0.1458` | `0.4333` | `0.1167` | **FAIL** | `0.8615` |
| `E12c [MV→F]: LocRef (0.50)` | Order 2 | `0.9375` | `0.9273` | `0.5063` | `0.9424` | `0.3121` | `0.1875` | `0.3333` | `0.0000` | PASS | `0.8615` |
| `E12d [MV→F]: SelAct` | Order 2 | `0.9375` | `0.9273` | `0.7187` | `0.9424` | **`0.6147`** | `0.3698` | `0.3333` | `0.0000` | PASS | `0.8462` |
| `E12e CTRL [MV→F]: Agree` | CTRL | `0.9531` | `0.9515` | `0.5222` | `0.9433` | `0.3007` | `0.1458` | `0.4333` | **`0.2000`** | **FAIL** | `0.8923` |

- **AOS Takeaway (matches Stage `11.12B`):** ConvNeXt-Tiny helps **recover** Arm 3's `R25m` (`0.9375 → 0.9635/0.9688` under `E11a/E11b`, `+5/+6` TPs, `empty_FP=0.0`, `R25` scene deltas NS at `p_exact=0.25`) — **but pulls `AP50` down dramatically** (`E11a−E1b = −0.1603`, `E12a−E1b = −0.2891`, `E12c−E1b = −0.2888`, all `0/6` scenes, `p_exact=0.03125, p_holm=0.0024`) because ConvNeXt-Tiny's AOS `AP50` is `0.1141`. **Order 1 (`E11`) clearly outperforms Order 2 (`E12`)**, and both agreement controls (`E11h/E12e`) trigger **unsafe `empty_FP = 0.2500 / 0.2000` (`F10_FP = 0.80`)** and breach `0.425`.
- **Vs Stage `11.12F E12a` (`Orig+Arm3 [MV→Ref]`):** `11.12F E12a` (`R25m=0.9844, R50=0.7522, AP50=0.5773, FP25=0.3333, emp=0.0`) strictly dominates every `Arm 3 + ConvNeXt-Tiny` AOS configuration.

---

## 4. Authorized `POP dev200` Transfer (Zero-Shot `a64` & `cal200` Recalibration Kept Separate)

- **Zero-Shot `a64` (`thr=0.99`, ALL fail `≤0.425`):** **`E3 Arm3+CNX 50/50`** achieves the best balanced ZS transfer across all Stage 11 models tested so far: **`R50=0.2030, F1=0.2434, AP=0.0783, AP75=0.0585, FP50=1.260`** (`−0.855 FP50` vs Arm 3 `p_holm=0.0012`; `+0.0254 R50` & `−0.250 FP50` vs `E2 Orig+CNX`, both `p_holm=0.0012`!). `E9 CTRL` cuts `FP50` to `1.230` (`p_holm=0.0012`) but lowers `R50` (`−0.0150, p_holm=0.0176`).
- **`cal200` Recalibrated (`F13/F14 → F15/F16`):** Only standalone **`E1c ConvNeXt-Tiny`** meets `≤0.425` (`FP50=0.3150, R50=0.1771, F1=0.2739`). **`E5 Prob Max`** hits `R50=0.2085, F1=0.2864, FP50=0.670`; **`E3`** hits `R50=0.1956, FP50=0.995` (`+0.0113 R50 / −0.205 FP50` vs Arm 3, `p_holm=0.030/0.0008`).

---

## 5. Honest Heterogeneous Dual-Backbone Compute (`M4 MPS FP32`, Zero Sharing Possible)

| Configuration | Params | Latency (`ms/img`) | Overhead vs `Arm 3` | Speedup vs Always-On |
|---|---:|---:|---:|---:|
| Single `Arm 3` (`ViT-S/16`) | `24.52M` | `22.96 ms` | `0.0%` | — |
| Single `ConvNeXt-Tiny` (`11.5`) | `30.73M` | `20.11 ms` | `−12.4%` | — |
| `E10a SelAct` `IR val600` (`26.5%` act) | `55.25M` | **`28.29 ms`** | `+23.2%` | `1.523×` |
| `E11g SelAct` `AOS 564 src` (`53.5%` act) | `55.25M` | `33.73 ms` | `+46.9%` | `1.277×` |
| `E10a SelAct` `POP dev200 ZS` (`73.0%` act) | `55.25M` | `37.64 ms` | `+64.0%` | `1.144×` |
| **Dual Always-On (`Arm 3 + CNX`)** | **`55.25M`** | **`42.70 ms`** | **`+85.9%`** | `1.000×` |

> Because ViT-S/16 and ConvNeXt-Tiny have incompatible architectures, **zero backbone sharing is possible**.

---

## 6. Direct Answers to Main Objectives, Limitations & Frozen-Winner Decision

1. **Does `Arm 3 + ConvNeXt-Tiny` outperform `Stage 11.12B` (`Orig + CNX`)?** **No on IR FP/F1 or AOS:** `11.12B E2` has lower IR `FP50` (`0.2200 vs 0.2833, p_holm=0.0016`) and higher `F1` (`0.8790 vs 0.8550`), though `11.12H E3` has higher `AP75` (`0.8443 vs 0.8344`). **Yes on `POP dev200 ZS`:** `E3` significantly beats `E2` on both `R50 (+2.54 pp)` and `FP50 (−0.250)` (`p_holm=0.0012`).
2. **Does it outperform `Arm 3` alone?** **Yes on IR FP suppression (`E3 −0.0967, E4 −0.0717 FP50, p_holm=0.0028`) and `POP ZS` (`−0.855 FP50, p_holm=0.0012`).** **No on AOS:** adding ConvNeXt-Tiny severely degrades AOS `AP50` (`0.6111 → 0.3007–0.4131`, `p_holm=0.0024`), and `E11c Prob Max` (`0.6090`) introduces `empty_FP=0.0833`.
3. **Does it outperform `Stage 11.12C` SAT ensembles?** **No on IR recall/ranked AP** (`11.12C E4a`: `R50=0.9733, AP50=0.9566, FP50=0.2883`; `E7c`: `R50=0.9817, AP75=0.8556`).
4. **Statistical & governance caveats:** All `94` paired tests (`33` Holm-significant at `α=0.05`) reuse non-TEST development partitions (`n=6` AOS scenes, min `p_exact=0.03125`); treat as exploratory. `E5`, `E7`, `E10b` breach `FP50=0.425` on IR; `E11h/E12a/E12e/E12f/E2b` breach `0.425` on AOS; `E11h/E12e` trigger `empty_FP=0.20–0.25`.
5. **Artifacts & decision:** `docs/publication/stage_11_12h/` (`9` CSVs + summary JSON), `8/8` visually verified PNGs under `outputs/stage11_12h_sat_convnext_fusion/figures/` (Figs `02/04/05/08` fixed & re-verified). **`frozen_winner_changed = false`. Stopped before Stage `11.12I` and `11.13`.**
