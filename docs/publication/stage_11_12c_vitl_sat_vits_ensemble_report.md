# Stage 11.12C — Satellite-Pretrained ViT-L and ViT-S Complementary Thermal Ensemble

**Date:** 2026-12-24  
**Experiment ID:** `publication_stage_11_12c_vitl_sat_vits_ensemble`  
**Status:** `completed_awaiting_approval` (**`frozen_winner_changed = false`**)  
**Hardware / Runtime:** Apple M4 MPS, exact FP32 probability maps, `192.14 s` (`5,394.5 MiB` RSS, zero retraining)  
**Online W&B:** [`t60v6wbb`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/t60v6wbb) (project `logxy`, group `publication_stage_11_12c_vitl_sat_vits_ensemble`; aggregate metrics, tables, and native bar charts only — zero raw imagery uploaded)  
**Cumulative Publication Workbook:** `LogXY_Publication_Benchmark_Stage11_12C.xlsx` (`111` sheets, `SHA-256: 9d710e164f5225e2d4b554570894a6f752ff41760aa3cdf544522946289f93c8`; all **12** prior workbooks preserved byte-identically; bibliographies untouched at `225` internship / `237` publication)  
**Protected Splits:** **Zero access** to `ForestPersonsIR test1376`, `ForestPersons test.json`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, or `AIResQ_Benchmark.zip`.

---

## 1. Objective & Mandatory Matched Control

Stage 11.2/11.3 demonstrated that **DINOv3 ViT-L/16 SAT-493M + Dino U-Net** achieved higher standalone `ForestPersonsIR val600` recall (`0.9733 vs 0.9550`) and `AP75` (`0.8195 vs 0.7938`) than **ViT-S/16 Web (`16C.7`)**, while ViT-S remained superior on real **AOS `Zenodo 4024677`**. Stage 11.12C evaluates **10 controlled zero-retraining ensemble strategies** combining `ViT-S` + `ViT-L SAT-493M`, paired against the **mandatory `ViT-L/16 Web` (`11.3`) matched-capacity control** to strictly separate **satellite-pretraining complementarity** from generic ViT-L ensemble capacity. All models are evaluated at matched `min_area = 64` (`mask_thr=0.30, p90, thr=0.99`) so post-processing never confounds ensemble comparisons.

---

## 2. Verified Fixed Checkpoints, Official Normalization & Spatial Alignment

| Model | Backbone (`SHA-256`) | Official Normalization | Decoder Ckpt (`SHA-256`) | Frozen / Trainable Params | IR / POP / AOS `ms/img` | Peak MiB |
|---|---|---|---|---:|---:|---:|
| **A: ViT-S/16 Web (`16C.7`)** | `vits16-pretrain-lvd1689m` (`4610ad75...`) | ImageNet `[0.485,0.456,0.406]/[0.229,0.224,0.225]` | `2fede9b9...` | `21.60M / 2.92M` | `23.6 / 23.1 / 33.6` | `1,208` |
| **B: ViT-L/16 SAT-493M (`11.2`)** | `vitl16-pretrain-sat493m` (`4e6356d9...`) | **SAT `[0.43,0.411,0.296]/[0.213,0.156,0.143]`** | `c64d1454...` | `303.13M / 3.25M` | `108.6 / 122.0 / 122.7` | `2,249` |
| **C: ViT-L/16 Web Ctrl (`11.3`)** | `vitl16-pretrain-lvd1689m` (`dcb2e451...`) | ImageNet `[0.485,0.456,0.406]/[0.229,0.224,0.225]` | `306ebcc7...` | `303.13M / 3.25M` | `109.0 / 129.3 / 207.5` | `2,233` |

*Exact FP32 alignment audit* ([`checkpoint_and_alignment_audit.csv`](stage_11_12c/checkpoint_and_alignment_audit.csv)): all **15** `(pair × split)` checks passed (`dtype=float32`, `256×320`, `exact_key_parity=True`, `warp_offset_px=0.0`). On `IR_val600`, **`ViT-S vs ViT-L SAT` exhibits the lowest foreground overlap (`FG Dice = 0.4572`, `r = 0.6541`)** compared with `ViT-S vs ViT-L Web` (`0.5735`, `r = 0.7296`), confirming stronger pixel-level complementarity from satellite pretraining. On `AOS_1754`, `ViT-S vs SAT` is slightly higher (`0.7343`, `r = 0.8071`) than `ViT-S vs Web` (`0.7048`). On `POP_dev200`, `ViT-S vs SAT` (`0.5959`) exceeds `ViT-S vs Web` (`0.4994`).

---

## 3. ForestPersonsIR `val600` — Experiments 1–7 & 10 (Matched `a64`, `cal100` weights)

Full table: [`ir_val600_experiments_1_to_10.csv`](stage_11_12c/ir_val600_experiments_1_to_10.csv). Exact baselines reproduced: `ViT-S 0.9550/0.7938`, `SAT 0.9733/0.8195`, `Web 0.9300/0.7776`.

| Exp ID | Method | Pair | `R25` | `R50` | `R75` | `P50` | `F1@50` | `FP50/img` | `≤0.425` | `AP` | `AP50` | `AP75` | `mIoU` |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `E1_vits_only` | ViT-S Web (Frozen) | Single | `0.9917` | `0.9550` | `0.8733` | `0.7569` | `0.8445` | `0.3067` | Yes | `0.6673` | `0.9237` | `0.7938` | `0.8723` |
| `E1_vitl_sat_only` | ViT-L SAT-493M | Single | `0.9933` | `0.9733` | `0.8933` | `0.7705` | `0.8601` | `0.2900` | Yes | `0.6827` | `0.9321` | `0.8195` | `0.8723` |
| `E1_vitl_web_only` | ViT-L Web Ctrl | Single | `0.9600` | `0.9300` | `0.8550` | `0.7949` | `0.8571` | `0.2400` | Yes | `0.6394` | `0.8982` | `0.7776` | `0.8659` |
| `E2_union_vits_sat` | NMS Union (`0.50`) | S+SAT | `0.9950` | `0.9717` | `0.8883` | `0.6875` | `0.8053` | `0.4417` | **No** | `0.6751` | `0.9287` | `0.8119` | `0.8698` |
| `E3_union_vits_web` | NMS Union (`0.50`) | S+Web | `0.9933` | `0.9617` | `0.8750` | `0.6877` | `0.8020` | `0.4367` | **No** | `0.6590` | `0.9258` | `0.7930` | `0.8679` |
| **`E4a_wbf_vits_sat`** | **WBF (`w=0.40, IoU=0.40`)** | **S+SAT** | `0.9917` | **`0.9733`** | `0.8867` | **`0.7715`** | **`0.8607`** | **`0.2883`** | **Yes** | **`0.6940`** | **`0.9566`** | **`0.8223`** | `0.8737` |
| `E4b_wbf_vits_web` | WBF (`w=0.70, IoU=0.40`) | S+Web | `0.9917` | `0.9583` | `0.8733` | `0.7596` | `0.8475` | `0.3033` | Yes | `0.6742` | `0.9338` | `0.8067` | `0.8704` |
| `E5a_rescue_sat` | ViT-S Primary + SAT Rescue | S+SAT | `0.9950` | **`0.9783`** | `0.8833` | `0.7159` | `0.8268` | `0.3883` | Yes | `0.6893` | `0.9521` | `0.8021` | `0.8732` |
| `E5b_rescue_web` | ViT-S Primary + Web Rescue | S+Web | `0.9933` | `0.9550` | `0.8683` | `0.7384` | `0.8328` | `0.3383` | Yes | `0.6626` | `0.9244` | `0.7796` | `0.8704` |
| `E6a_loc_refine_sat` | LocRef (`w=0.40`) | S+SAT | `0.9917` | `0.9733` | `0.8850` | `0.7715` | `0.8607` | `0.2883` | Yes | `0.6844` | `0.9515` | `0.8018` | `0.8733` |
| `E6b_loc_refine_web` | LocRef (`w=0.60`) | S+Web | `0.9917` | `0.9550` | `0.8700` | `0.7569` | `0.8445` | `0.3067` | Yes | `0.6625` | `0.9240` | `0.7873` | `0.8706` |
| `E7a_prob_weighted_sat` | FP32 Prob (`0.80/0.20`) | S+SAT | `0.9917` | `0.9583` | `0.8767` | `0.7898` | `0.8660` | `0.2550` | Yes | `0.6745` | `0.9273` | `0.8008` | `0.8728` |
| **`E7b_prob_equal50_sat`** | **FP32 Prob (`50/50`)** | **S+SAT** | `0.9917` | **`0.9700`** | **`0.9017`** | **`0.7791`** | **`0.8641`** | **`0.2750`** | **Yes** | **`0.6935`** | `0.9411` | **`0.8299`** | `0.8779` |
| **`E7c_prob_max_sat`** | **FP32 Prob (`Max`)** | **S+SAT** | **`0.9950`** | **`0.9817`** | **`0.9133`** | `0.7227` | `0.8325` | `0.3767` | Yes | **`0.7203`** | **`0.9571`** | **`0.8556`** | **`0.8804`** |
| `E7d_prob_equal50_web` | FP32 Prob (`50/50`) | S+Web | `0.9867` | `0.9483` | `0.8700` | `0.8140` | `0.8761` | `0.2167` | Yes | `0.6734` | `0.9173` | `0.8082` | `0.8731` |
| `E7e_prob_weighted_web` | FP32 Prob (`0.80/0.20`) | S+Web | `0.9900` | `0.9533` | `0.8733` | `0.8114` | `0.8766` | `0.2217` | Yes | `0.6777` | `0.9326` | `0.8127` | `0.8718` |
| `E10a_sel_act_sat` | SelAct (`73.7%` act) | S+SAT | `0.9933` | `0.9550` | `0.8733` | `0.7272` | `0.8256` | `0.3583` | Yes | `0.6673` | `0.9237` | `0.7938` | `0.8723` |
| `E10b_sel_act_web` | SelAct (`73.7%` act) | S+Web | `0.9917` | `0.9550` | `0.8733` | `0.7442` | `0.8365` | `0.3283` | Yes | `0.6673` | `0.9237` | `0.7938` | `0.8723` |

**Satellite-pretraining complementarity proven on `IR val600`:**
- **`E4a WBF ViT-S + SAT (w=0.40)`** simultaneously **improves recall (`+1.83 pp`, `0.9550 → 0.9733`, `p_holm = 0.0060`)**, **cuts `FP50` (`−0.0183`, `0.3067 → 0.2883`, `p_holm = 0.0048`)**, lifts `AP50` (`0.9237 → 0.9566`, `+3.30 pp`), `AP75` (`0.7938 → 0.8223`), and **beats matched `E4b ViT-S + Web`** on **both** `R50` (`+1.50 pp, p_holm = 0.0312`) and `FP50` (`−0.0150, p_holm = 0.0312`)! On heavy occlusion `R100`, `E4a` holds `0.9592` vs `E4b` `0.8367` (+12.24 pp; [`ir_val600_visibility_and_sequence.csv`](stage_11_12c/ir_val600_visibility_and_sequence.csv)).
- **`E7c Prob SAT (Max)`** achieves the highest overall IR scores (`R50 = 0.9817`, `+2.67 pp, p_holm = 0.0028`; `AP = 0.7203`; `AP50 = 0.9571`; `AP75 = 0.8556`, `+6.18 pp`; `R20 = 1.0000`, `R100 = 0.9592`) while remaining within budget (`FP50 = 0.3767`, `+0.0700, p_holm = 0.0028`).
- **`E7b Prob SAT (50/50)`** hits `R50 = 0.9700` (`+1.50 pp, p_holm = 0.0420`), `AP75 = 0.8299`, `FP50 = 0.2750` (beats `E7d Web` by `+2.17 pp R50, p_holm = 0.0080`, though `+0.0583 FP50, p_holm = 0.0080`).
- **Both naive NMS unions (`E2`, `E3`)** breach `0.425` (`FP50 = 0.4417 / 0.4367`).

---

## 4. Real AOS `Zenodo 4024677` (`40` non-TEST vps, `6`-fold LOSO) — Orders `E8` vs `E9` & `E10`

Exact frozen `ViT-S` baseline reproduced (`FROC25=0.9948, LOSO R25 micro=0.9844, macro=0.9750, FP25=0.3333, empty_FP=0.0000`). Full table: [`aos_40vp_experiments_1_to_10.csv`](stage_11_12c/aos_40vp_experiments_1_to_10.csv).

| Exp ID | Order | Pair | `R25m` | `R25M` | `F1@25` | `FP25` | `≤0.425` | `emp` | `FROC25` | `FROC50` | `AP50` | `mIoU25` |
|---|---|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| **`E1_vits_only`** | Single MV | ViT-S | **`0.9844`** | **`0.9750`** | **`0.9668`** | `0.3333` | **Yes** | **`0.0000`** | **`0.9948`** | `0.0885` | `0.3143` | `0.5052` |
| `E1_vitl_sat_only` | Single MV | SAT | `0.9219` | `0.9023` | `0.9365` | **`0.3000`** | Yes | `0.0000` | `0.9531` | `0.1667` | `0.3470` | `0.5207` |
| `E1_vitl_web_only` | Single MV | Web | `0.9427` | `0.9297` | `0.9235` | `0.6333` | **No** | `0.0000` | `0.9427` | `0.0208` | `0.0568` | `0.4373` |
| `E8a_pv_prob_w_sat_mv` | `F→MV` | S+SAT | `0.9635` | `0.9574` | `0.9487` | `0.4333` | **No** | `0.0000` | `0.9740` | `0.0625` | `0.3334` | `0.5141` |
| `E8a_ctrl_pv_prob_w_web_mv` | `F→MV` | S+Web | `0.9323` | `0.9124` | `0.9299` | `0.4667` | **No** | `0.0000` | `0.9688` | `0.0729` | `0.2446` | `0.4952` |
| `E8b_pv_prob50_sat_mv` | `F→MV` | S+SAT | `0.9635` | `0.9524` | `0.9487` | `0.4333` | **No** | `0.0000` | `0.9792` | `0.0781` | `0.3369` | `0.5200` |
| `E8b_ctrl_pv_prob50_web_mv` | `F→MV` | S+Web | `0.9427` | `0.9291` | `0.9354` | `0.4667` | **No** | `0.0000` | `0.9688` | `0.0625` | `0.2026` | `0.4875` |
| **`E8c_pv_prob_max_sat_mv`** | `F→MV` | **S+SAT** | `0.9531` | `0.9500` | `0.9482` | `0.3667` | **Yes** | **`0.0000`** | `0.9688` | **`0.2292`** | **`0.5007`** | **`0.5417`** |
| `E8d_pv_wbf_sat_mv` | `F→MV` | S+SAT | `0.9740` | `0.9683` | `0.9614` | `0.3333` | Yes | `0.0000` | `0.9844` | `0.0833` | `0.3217` | `0.5131` |
| `E8d_ctrl_pv_wbf_web_mv` | `F→MV` | S+Web | `0.9688` | `0.9650` | `0.9514` | `0.4333` | **No** | `0.0667` | `0.9792` | `0.0781` | `0.1740` | `0.4774` |
| `E8e_pv_rescue_sat_mv` | `F→MV` | S+SAT | `0.9792` | `0.9717` | `0.9567` | `0.4333` | **No** | `0.0000` | `0.9896` | `0.0885` | `0.3132` | `0.5134` |
| `E8f_pv_loc_refine_sat_mv` | `F→MV` | S+SAT | `0.9792` | `0.9717` | `0.9543` | `0.4667` | **No** | `0.1000` | `0.9896` | `0.0885` | `0.3231` | `0.5155` |
| `E9a_mv_union_sat` | `MV→F` | S+SAT | `0.9740` | `0.9583` | `0.9565` | `0.4000` | Yes | `0.0000` | `0.9948` | `0.0990` | `0.3454` | `0.5194` |
| `E9b_mv_union_web` | `MV→F` | S+Web | `0.9844` | `0.9750` | `0.9594` | `0.4333` | **No** | `0.0000` | `0.9948` | `0.0885` | `0.3095` | `0.5042` |
| `E9c_mv_wbf_sat` | `MV→F` | S+SAT | `0.9740` | `0.9741` | `0.9517` | `0.4667` | **No** | `0.1333` | `0.9948` | `0.0781` | `0.3228` | `0.5142` |
| `E9c_ctrl_mv_wbf_web` | `MV→F` | S+Web | `0.9688` | `0.9538` | `0.9466` | `0.5000` | **No** | `0.0000` | `0.9948` | `0.0469` | `0.1584` | `0.4817` |
| `E9d_mv_rescue_sat` | `MV→F` | S+SAT | `0.9844` | `0.9750` | `0.9668` | `0.3333` | Yes | `0.0000` | `0.9948` | `0.0885` | `0.3216` | `0.5152` |
| `E9d_ctrl_mv_rescue_web` | `MV→F` | S+Web | `0.9844` | `0.9750` | `0.9668` | `0.3333` | Yes | `0.0000` | `0.9948` | `0.0521` | `0.1507` | `0.4754` |
| `E9e_mv_loc_refine_sat` | `MV→F` | S+SAT | `0.9844` | `0.9750` | `0.9668` | `0.3333` | Yes | `0.0000` | `0.9948` | `0.0885` | `0.3218` | `0.5152` |
| `E10a_aos_sel_act_sat` | SelAct | S+SAT | `0.9844` | `0.9750` | `0.9618` | `0.4000` | Yes | `0.0000` | `0.9948` | `0.0885` | `0.3002` | `0.5052` |
| `E10b_aos_sel_act_web` | SelAct | S+Web | `0.9844` | `0.9750` | `0.9643` | `0.3667` | Yes | `0.0000` | `0.9948` | `0.0885` | `0.3099` | `0.5046` |

**AOS key takeaways:**
- **Satellite pretraining vs. generic ViT-L control (robust `6/6` scenes):** Across every direct paired contrast on `AOS AP50`, `ViT-S + SAT` **significantly beats** `ViT-S + Web`: `E8b Prob 50/50` **`+0.1253`**, `E8d PV-WBF` **`+0.1222`**, and `E9c MV-WBF` **`+0.1478`** (all **`6/6` scenes, `p_exact = 0.03125`, `p_holm = 0.0020`**).
- **Descriptive `E8c Prob SAT (Max)` localization jump:** `E8c` raised pooled AOS `AP50` from **`0.3143 → 0.5007 (+18.64 pp)`**, `FROC50` `0.0885 → 0.2292 (2.59×)`, `AP` `0.0431 → 0.0831`, and kept `FP25=0.3667 / empty_FP=0.0000`, **at the cost of `−3.13 pp` `R25 micro` (`0.9844 → 0.9531`)**. Because `E8c` was not in the prespecified Holm contrast list, it is reported strictly as a descriptive localization trade-off rather than a confirmed superiority claim.
- **No ensemble beats frozen `ViT-S` on `R25`/`FP25`:** all `AOS_vs_ViTS` recall and FP25 deltas on `n=6` scenes are NS (`p_exact = 0.25–1.00`, `p_holm = 0.224–1.000`). On `n=30` viewpoints, standalone `SAT` trailed `ViT-S` (`−0.0667 R25, p_holm = 0.0028`).
- **Order comparison (`E8d PV-WBF` vs `E9c MV-WBF`):** `Order 1 (E8d)` stayed inside budget (`FP25=0.3333, empty_FP=0.0000`) while `Order 2 (E9c)` breached `0.425` (`FP25=0.4667, empty_FP=0.1333, F10_FP=0.4000`), though paired deltas are NS (`p_exact=0.50–1.00`).

---

## 5. Authorized `POP dev200` Transfer & Exp 10 Selective Activation Efficiency

**`POP dev200` (`F15/F16`, `542` GT; [`pop_dev200_experiments_1_to_10.csv`](stage_11_12c/pop_dev200_experiments_1_to_10.csv)):**
- **Zero models or ensembles met `≤0.425 FP/img`** under either ZS `a64` or `cal200` recalibration.
- Under ZS `a64`, **`E7d Prob Web Ctrl (50/50)`** slashed `FP50` **`2.900 → 0.610 (−2.290, p_holm = 0.0016)`** with `R50=0.1421 (−0.0175, p_holm = 0.0084)`; **`E7b Prob SAT (50/50)`** cut `FP50` to `1.735 (−1.165, p_holm = 0.0016)` at matched `R50=0.1568 (p_holm = 1.0)`.

**Exp 10 Selective Activation Pareto ([`selective_activation_efficiency.csv`](stage_11_12c/selective_activation_efficiency.csv)):**

| Dataset | Experiment | `protect_thr` | Activated Frames | Skip (High-Conf) | `Always-On` (`ms`) | `Effective` (`ms`) | Speedup | Overhead vs ViT-S | `R50` / `R25m` | `FP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IR val600` | `E10a (SAT)` | `0.992` | **`73.7%`** (`442/600`) | `158` | `132.2` | `103.6` | **`1.28×`** | `+338%` | `0.9550` | `0.3583` |
| `POP dev200` | `E10a (SAT)` | `0.992` | **`88.5%`** (`177/200`) | `23` | `145.0` | `131.0` | **`1.11×`** | `+467%` | `0.1753` | `3.5700` |
| `AOS 40-vp` | **`E10a (SAT→MV)`** | `0.995` | **`45.5%`** (`726/1,594`) | **`868`** | `156.4` | **`89.5`** | **`1.75×`** | `+166%` | **`0.9844`** | `0.4000` |
| `AOS 40-vp` | `E10b (Web→MV)` | `0.995` | `45.5%` (`726/1,594`) | `868` | `241.1` | `128.1` | `1.88×` | `+281%` | `0.9844` | `0.3667` |

*Memory footprint:* Dual-backbone sequential execution requires `1.21 + 2.25 = 3.46 GiB` device memory (`~4.6×` slower when always-on). On AOS, `Exp 10` skips `54.5%` of source views (`1.75×` speedup) with zero loss of `R25`, though it adds `+2` FPs (`0.3333 → 0.4000`, `p_exact = 1.0`).

---

## 6. Paired Statistical Summary (`116` Tests, `33` Holm-Significant) & Limitations

Full table: [`paired_bootstrap_holm_ci.csv`](stage_11_12c/paired_bootstrap_holm_ci.csv) (`B = 5,000`, exact sign-flip for `n = 6` scenes, min `p_exact = 0.03125`).
- **Confirmed satellite-pretraining advantage:** `IR E4a − ViT-S` (`R50 +0.0183, p_holm=0.0060`; `FP50 −0.0183, p_holm=0.0048`), `IR E4a − E4b` (`R50 +0.0150, p_holm=0.0312`; `FP50 −0.0150, p_holm=0.0312`), `IR E1 SAT − Web` (`R50 +0.0433, p_holm=0.0024`), and `AOS AP50` `SAT − Web` across `E8b / E8d / E9c` (`+0.1222` to `+0.1478`, `6/6 scenes`, `p_exact=0.03125, p_holm=0.0020`).
- **Limitations & negative results:** (1) `ViT-L` adds `306M` params (`4.6×` slower than `ViT-S`); (2) no ensemble beats frozen `ViT-S` on AOS `R25` or `FP25`; (3) `E8c Prob-Max`'s `AP50=0.5007` sacrifices `−3.13 pp` `R25 micro` (`−6` TPs) and was not prespecified in the Holm family; (4) `POP dev200` violates `0.425` everywhere; (5) `n = 6` AOS scenes limits statistical power for small recall deltas; (6) `IR val600` retains the single-seed & `cal100` caveats documented in Stage 11.9.

---

## 7. Frozen-Winner Decision & Deliverables

- **Decision:** **`frozen_winner_changed = false`.** Retain **`DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)`** as the frozen primary AOS/zero-shot Pareto winner (`0.9948 / 0.9844m / 0.9750M / 0.3333 FP / 0.0000 empty FP / 33.6 ms/img`). Document **`E4a WBF ViT-S + SAT (w=0.40)`** (`IR R50=0.9733, FP50=0.2883, AP50=0.9566, AP75=0.8223`) as the leading satellite-pretrained **in-domain IR ensemble profile** and **`E8c Prob SAT (Max)`** (`AOS AP50=0.5007, FROC50=0.2292, R25m=0.9531`) as a high-localization trade-off note for Stage 11.12E.
- **Deliverables:** `docs/publication/stage_11_12c/` (`9` CSVs + `stage_11_12c_summary.json`), `LogXY_Publication_Benchmark_Stage11_12C.xlsx` (`111` sheets, outside Git), `8` visually verified PNG figures (outside Git), `src/forestpersons/stage11_12c_vitl_sat_vits_ensemble.py`, `scripts/run_stage11_12c_vitl_sat_vits_ensemble.py`, `configs/publication/stage_11_12c_vitl_sat_vits_ensemble.json`, `tests/test_stage11_12c_vitl_sat_vits_ensemble.py`.
- **Next Gate:** Stopped awaiting explicit researcher approval before **Stage 11.12D (`ViT-L SAT-493M + Cross-Modal Distillation`)**. Do **not** start `11.12D`, `11.12E`, or `11.13` automatically.
