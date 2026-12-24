# Stage 11.12F — Original ViT-S and SAT-Distilled ViT-S Recall–Localization Complementary Fusion

- **Status:** `COMPLETED_AWAITING_APPROVAL` (stopped before Stage `11.12G`–`11.12I` and `11.13`)
- **Date:** 2026-12-24
- **Execution:** Apple M4 MPS FP32 (`108.36 s`, **zero retraining**, strict out-of-fold Arm 3 checkpoints)
- **Live W&B Run:** [`m1prrpjx`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/m1prrpjx) (`online_ok`, `project=logxy`, `group=publication_stage_11_12f_vits_sat_distill_fusion`)
- **Cumulative Workbook:** `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12F.xlsx` (**`138` sheets**, SHA-256: `a4c66a231c7e29b4e6e870cb9c006828e81d639de1a866c7c9e3d4411d256513`)
- **Frozen Winner Preserved:** **`frozen_winner_changed = false`** — `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` + canonical `MR-25` remains the unreplaced primary winner pending explicit author approval.

---

## 1. Provenance, Guardrails & Out-of-Fold Verification

- **Fixed Checkpoints (SHA-256 verified):**
  - Backbone `facebook/dinov3-vits16-pretrain-lvd1689m`: `4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d`
  - **Model A (Original ViT-S 16C.7):** `2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161`
  - **Model B (Stage 11.12D Arm 3 OOF checkpoints, strictly `scene s → fold s`):**
    - `O1`: `fc9ed5f277730bbcbab40a30edc0ef2021a58e32692d6efd12400d9991927ce4`
    - `O2`: `c8c380a68d262962aaa5e61b1ba1bf217abd0da258c8f3ca58e631d50f91cad2`
    - `O3`: `278b267069621546f565672b451534afad5fea8b2a92161d1fc4363ceed25ea2`
    - `O4`: `8d25c90066c9ab7eda33dd7c7e1c142425cc827704c47daf0da734fbad4b80ec`
    - `O5`: `af7b4875d9fdcfcb554c23ad2a8a2730d1538c034183140de8e466ed4320355c`
    - `O6` (representative for IR/POP and empty `F8/F10`): `d47ad491a13254516260b0a1997232ebbd5286a783cfaf7f697c0356da9a93b8`
- **Zero Lock Breach:** `ForestPersons test.json`, `ForestPersonsIR test1376`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, and `AIResQ_Benchmark.zip` were never accessed.
- **Preserved Artifacts:** All **`15` prior workbooks** verified byte-identically; bibliographies unchanged (`225` internship / `237` publication).
- **Exact Baseline Reproduction:**
  - `IR val600`: `E1` `R50=0.9550 / AP75=0.7938`, `E2` `R50=0.9617 / AP75=0.8488` (mean foreground area `≥0.30`: `1.68%` Orig vs `0.60%` Arm 3 — **2.8× tighter masks**).
  - `AOS 40-vp`: `E1` `R25m=0.9844 / R25M=0.9750 / FROC25=0.9948 / AP50=0.3143 / FP25=0.3333 / emp=0.0000`; `E2` `R25m=0.9375 / R50=0.7187 / AP50=0.6111 / FP25=0.3333 / emp=0.0000`.
- **Spatial Alignment (`0.00 px` warp offset, `float32`, exact key parity):**
  - `IR_cal100`: `r=0.9746`, `FG Dice=0.9496` · `IR_val600`: `r=0.6623`, `FG Dice=0.4737` · `AOS_1594_src`: `r=0.7898`, `FG Dice=0.7149` · `POP_cal200`: `r=0.6082`, `FG Dice=0.4779` · `POP_dev200`: `r=0.6841`, `FG Dice=0.5887`.
- **6-Fold Empty-Scene (`F8/F10`) Raw `0.99` Diagnostic:** `O1=0.70, O2=0.90, O3=0.70, O4=0.80, O5=0.90, O6=0.80` raw FP/vp at fixed `0.99` — all become `0.0000` at LOSO-calibrated thresholds (note the importance of threshold calibration for empty-forest rejection).

---

## 2. Headline Results — AOS Zenodo 4024677 (`40` non-TEST vps, Strict 6-Fold OOF LOSO)

| System | Order | R25 micro | R25 macro | R50 | AP50 | FROC25 | FROC50 | FP25 | Emp FP | Budget | TP25 (+/−) | Ctr Err (px) | Pareto |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|
| `E1: Orig ViT-S MR-25` | Single | `0.9844` | `0.9750` | `0.5513` | `0.3143` | `0.9948` | `0.0885` | `0.3333` | `0.0000` | PASS | `0 / 0` | `2.345` | — |
| `E2: Arm 3 OOF MR-25` | Single | `0.9375` | `0.9273` | `0.7187` | `0.6111` | `0.9531` | `0.3698` | `0.3333` | `0.0000` | PASS | `1 / 10` | `2.469` | — |
| **`E10a: NMS Union`** | MV→Fuse | **`0.9896`** | **`0.9833`** | `0.6741` | `0.4794` | `0.9948` | `0.2344` | `0.4000` | `0.0000` | PASS | `1 / 0` | `2.430` | **★** |
| `E10b: WBF (0.50)` | MV→Fuse | `0.9844` | `0.9808` | `0.6390` | `0.4281` | `0.9948` | `0.2135` | `0.4667` | `0.1500` | **FAIL** | `2 / 2` | `2.514` | — |
| `E10c/d: Rescue / LocRef` | MV→Fuse | `0.9844` | `0.9750` | `0.6813` | `0.4729` | `0.9948` | `0.1615/0.1563` | `0.3333` | `0.0000` | PASS | `0 / 0` | `2.566` | — |
| `E10e: Selective (<0.992)` | MV→Fuse | `0.9844` | `0.9750` | `0.5513` | `0.3143` | `0.9948` | `0.0885` | `0.3333` | `0.0000` | PASS | `0 / 0` | `2.345` | — |
| `E11 CTRL: Agree Only` | CTRL | `0.9531` | `0.9523` | `0.6139` | `0.4126` | `0.9635` | `0.2083` | `0.4667` | `0.1333` | **FAIL** | `2 / 8` | `2.511` | — |
| `E9a: Prob Mean (50/50)` | Fuse→MV | `0.9583` | `0.9583` | `0.6838` | `0.4763` | `0.9688` | `0.2552` | `0.3667` | `0.0000` | PASS | `1 / 6` | `2.485` | — |
| **`E9b: Prob Max`** | Fuse→MV | `0.9531` | `0.9508` | **`0.7840`** | **`0.6597`** | `0.9635` | **`0.4115`** | `0.4000` | `0.0000` | PASS | `1 / 7` | `2.433` | **★** |
| `E9c: Prob W (Nested)` | Fuse→MV | `0.9583` | `0.9583` | `0.6155` | `0.4281` | `0.9688` | `0.2552` | `0.4000` | `0.0000` | PASS | `1 / 6` | `2.430` | — |
| `E9d: Per-View WBF` | Fuse→MV | `0.9688` | `0.9650` | `0.6312` | `0.4243` | `0.9792` | `0.2396` | `0.4000` | `0.0000` | PASS | `1 / 4` | `2.502` | — |
| `E9e: Per-View Rescue` | Fuse→MV | `0.9635` | `0.9617` | `0.6804` | `0.4567` | `0.9740` | `0.1406` | `0.4333` | `0.0000` | **FAIL** | `0 / 4` | `2.484` | — |
| `E9f: Prob Selective` | Fuse→MV | `0.9635` | `0.9617` | `0.5956` | `0.3630` | `0.9740` | `0.0781` | `0.3667` | `0.0000` | PASS | `0 / 4` | `2.491` | — |
| **`E12a: Rec-Pres (Nested)`** | **MV→Ref** | **`0.9844`** | **`0.9750`** | **`0.7522`** | **`0.5773`** | **`0.9948`** | **`0.3177`** | **`0.3333`** | **`0.0000`** | **PASS** | **`0 / 0`** | `2.526` | **★** |
| `E12b: Rec-Pres (Nested)` | PV→MR25 | `0.9583` | `0.9583` | `0.6814` | `0.5141` | `0.9688` | `0.2552` | `0.3000` | `0.0000` | PASS | `0 / 5` | `2.477` | — |

### Principal Hypothesis Verification (`E12a` vs `E12b`)
- **`E12a [MV→Ref]` (strict 5-scene nested LOSO):** Preserves **exact** `R25m=0.9844` (`0` TPs gained, `0` TPs lost across `477/658` refined boxes, `154` unmatched, `27` safety-guard rejected), raises **`R50` by `+20.09 pp`** (`0.5513 → 0.7522`, beating BOTH `E1` and `E2 0.7187`!), lifts **`AP50` by `+0.2630`** (`0.3143 → 0.5773`, `5/1/0` scenes, `p_raw=0.0004, p_exact=0.0625, p_holm=0.0044`), lifts **`FROC50` `0.0885 → 0.3177`**, and keeps **`FP25=0.3333`, `empty_FP=0.0000`**.
- **Vs `E2 Arm 3`:** `E12a` beats `E2` on `R25` (`+4.77 pp` scene `p_holm=0.0084` / `+4.94 pp` vp `p_holm=0.0012`) and `F1@25` (`+2.89 pp` vp `p_holm=0.0036`) with only a non-significant `−0.0256` `AP50` difference (`p_holm=0.0696`).
- **Why `E12a` strictly beats `E12b`:** Refining boxes *before* geometric consensus (`E12b`) shifts projected viewpoints and **loses `5` true positives** (`R25m 0.9844 → 0.9583`), demonstrating that **post-consensus refinement (Order 2)** is essential.
- **Extent vs Centroid Subtlety:** `E12a` raises `mean_matched_iou25` from `0.5052 → 0.5551` (`+0.0499`) while `ctr_err_px` increases slightly (`2.345 → 2.526 px`), indicating the gain comes from *tighter bounding-box extent* rather than centroid shift.
- **Thermal-only Pareto Frontier (ALL `FP25 ≤ 0.425, empty_FP = 0.0000`):** `E10a NMS` (`0.9896 / 0.4794`, matching RGB–T `MR-28 B P2b` recall!), `E12a Rec-Pres` (`0.9844 / 0.5773`), and `E9b Prob Max` (`0.9531 / 0.6597`, `R50=0.7840`).

---

## 3. ForestPersonsIR `val600` & POP `dev200` Results

- **IR `val600` (`cal100`-selected, `a64`, `test1376` locked):**
  - `E1 Orig`: `R50=0.9550, AP50=0.9237, AP75=0.7938, F1=0.8445, FP50=0.3067, frag=8`
  - `E2 Arm 3 (O6)`: `R50=0.9617, AP50=0.9469, AP75=0.8488, F1=0.8214, FP50=0.3800, frag=8`
  - `E4 WBF (w=0.20)`: `R50=0.9633, AP50=0.9480, AP75=0.8451, F1=0.8513, FP50=0.3000` (PASS)
  - `E6 LocRef (0.40)`: `R50=0.9650, AP75=0.8248, F1=0.8534, FP50=0.2967` (PASS)
  - `E7a Prob Mean`: `R50=0.9650, AP75=0.8461, FP50=0.3400, frag=6` (PASS)
  - `E7b Prob Max`: `R50=0.9700, AP50=0.9588, AP75=0.8611, frag=5` — **FAIL budget (`FP50=0.4333`)**
  - `E12 Rec-Pres (w=0.00)`: `R50=0.9583, AP75=0.8283, FP50=0.3033` (cuts `Arm 3` `FP50` by `−0.0767`, `p_holm=0.0028`!)
  - `E11 CTRL Agree`: `R50=0.9667, F1=0.8848, FP50=0.2183, frag=5` (diagnostic control only).
- **POP `dev200` (Zero-Shot `a64` & `cal200` recalibrated — ALL FAIL `≤0.425`):**
  - Cross-dataset shift remains unsolved (`ZS FP50=1.48–3.93`; `recal FP50=0.625–1.85`).
  - However, `E2 Arm 3` significantly outperforms `E1` on POP ZS (`R50 +3.42 pp, p_holm=0.0016`; `FP50 2.90 → 2.115, p_holm=0.0016`), and `E7a Prob Mean` cuts `FP50` to `1.545` (`p_holm=0.0016`).

---

## 4. Honest Dual-Model Compute & Memory Overhead (Apple M4 MPS FP32)

| Configuration | Params | Latency (ms/img) | Overhead vs Single | Speedup vs Indep |
|---|---:|---:|---:|---:|
| Single `Orig ViT-S` (16C.7) | `24,520,825` | `22.39 ms` | `0.0%` | — |
| Single `Arm 3` (`OOF`) | `24,520,825` | `22.39 ms` | `0.0%` | — |
| **Shared-Backbone Dual Decoder** | **`27,445,106`** | **`31.45 ms`** | **`+40.5%`** | **`1.427×`** |
| Independent Two-Model | `49,041,650` | `44.87 ms` | `+100.4%` | `1.000×` |

> Dual-model fusion is **never zero-overhead**. Sharing the frozen `ViT-S/16` backbone cuts runtime overhead from `+100.4%` to `+40.5%` (`+2.92M` decoder params).

---

## 5. Limitations, Negative Findings & Governance

- **Exploratory Dev-Set Caveat:** All `106` paired tests (`29` Holm-significant at `α=0.05`) reuse the non-TEST development partitions (`AOS n=6` scenes / `30` vps, `IR val600`, `POP dev200`) and must be interpreted as exploratory rather than fresh blind confirmation.
- **Small Scene Sample (`n=6`):** On `n=6` AOS scenes, minimum two-sided exact sign-flip `p` is `0.03125` (`6/6` wins; `E12a` achieves `5/1/0`, `p_exact=0.0625`, `p_holm=0.0044` on bootstrap).
- **Negative Findings:** `E10b WBF` (`FP25=0.4667, emp=0.15`), `E11 CTRL` (`FP25=0.4667, emp=0.1333, R25m=0.9531`), `E9e` (`FP25=0.4333`), `E12b` (`−5` TPs), `IR E3/E5/E7b/E8` (`FP50=0.433–0.490`), and `POP dev200` (`all >0.425`).
- **Artifacts:** `docs/publication/stage_11_12f/` (`9` CSVs + `stage_11_12f_summary.json`), `8/8` visually verified PNGs under `outputs/stage11_12f_vits_sat_distill_fusion/figures/` (Fig 02 regenerated to remove label overlap).
- **Decision:** **Do not auto-promote.** `E12a [MV→Ref]` is a strong optional promotion candidate (`+26.3 pp AP50`, `+20.1 pp R50`, exact `R25m=0.9844`, `FP25=0.3333`, `empty_FP=0.0000`, `+40.5%` shared-backbone latency). **Stopped before Stage `11.12G`–`11.12I` and `11.13`.**
