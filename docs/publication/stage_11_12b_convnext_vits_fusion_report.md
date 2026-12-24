# Stage 11.12B — ConvNeXt-Tiny + ViT-S Complementary Thermal Detection Fusion

**Date:** 2026-12-24  
**Experiment ID:** `publication_stage_11_12b_convnext_vits_fusion`  
**Status:** `completed_awaiting_approval` (**`frozen_winner_changed = false`**)  
**Hardware / Runtime:** Apple M4 MPS, exact FP32 probability maps, `64.71 s` (`5,242.7 MiB` RSS, zero retraining)  
**Online W&B:** [`lajp2xp0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/lajp2xp0) (project `logxy`, group `publication_stage_11_12b_convnext_vits_fusion`; aggregate metrics, tables, and native bar charts only — zero raw imagery uploaded)  
**Cumulative Publication Workbook:** `LogXY_Publication_Benchmark_Stage11_12B.xlsx` (`102` sheets, `SHA-256: 30a19c412cb31c0d74085275e8fc348888173d09ea064402ee1ca1701847d5cc`; all **11** prior workbooks preserved byte-identically; bibliographies untouched at `225` internship / `237` publication)  
**Protected Splits:** **Zero access** to `ForestPersonsIR test1376`, `ForestPersons test.json`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, or `AIResQ_Benchmark.zip`.

---

## 1. Objective & Research Questions

Stage 11.5 demonstrated low cross-architecture CKA (`0.19–0.38`) and complementary operating profiles between **DINOv3 ViT-S/16 Web + Dino U-Net (`16C.7`, `min_area=64`)** and **DINOv3 ConvNeXt-Tiny Web + Dino U-Net (`Stage 11.5`)** under matched `LVD-1689M` pretraining. Stage 11.12B tests **10 controlled zero-retraining fusion configurations** across three non-TEST benchmarks while preserving unmatched ViT-S detections in all primary candidates:

1. **RQ1 (Localization vs. Recall):** Can ConvNeXt-Tiny improve localization (`AP50`/`AP75`/`mIoU`) while preserving ViT-S recall (`R50`/`R25`) within the `0.425 FP/image` reference budget?
2. **RQ2 (Representation-to-Detection Transfer):** Does low feature CKA (`0.19–0.38`) translate into statistically significant detection or false-positive improvements after Holm–Bonferroni correction?
3. **RQ3 (Fusion Order on AOS):** Does `Order 1: Per-View Fusion → Canonical MR-25 Consensus (E9)` outperform `Order 2: Independent MR-25 Consensus → Fusion (E8)`?

---

## 2. Verified Fixed Checkpoints, Compute & Spatial Alignment

| Model | Backbone ID (`SHA-256`) | Decoder Checkpoint (`SHA-256`) | Frozen Params | Trainable Params | B=1 / AOS Cache `ms/img` | Peak MiB |
|---|---|---|---:|---:|---:|---:|
| **A: ViT-S/16 Web (`16C.7`, Frozen)** | `facebook/dinov3-vits16-pretrain-lvd1689m` (`4610ad75...`) | `dino_unet_trainable.pt` (`2fede9b9...`) | `21,596,544` | `2,924,281` | `22.94` / `33.64` | `1,204.19` |
| **B: ConvNeXt-Tiny Web (`11.5`)** | `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` (`bd30a945...`) | `convnext_tiny_lvd1689m_dino_unet_pseudo_e10.pt` (`8e5d72e2...`) | `27,820,128` | `2,911,993` | `21.77` / `19.83` | `1,226.27` |
| **Dual-Backbone Combined (A + B)** | Matched `LVD-1689M` | Zero new trainable parameters | `49,416,672` | `5,836,274` | `44.71` / `53.46` | sequential |

Measured `POP cal200/dev200` caching latency in this run: `ViT-S` `24.40 / 23.09 ms/img`, `ConvNeXt-Tiny` `19.50 / 19.42 ms/img` (combined `~42.5–43.9 ms/img`).

Exact FP32 probability-map spatial alignment audit ([`checkpoint_and_alignment_audit.csv`](stage_11_12b/checkpoint_and_alignment_audit.csv)) passed on all 5 splits (`dtype=float32`, `256×320`, `exact_key_parity=True`, `warp_offset_px=0.0`):

| Split | `n_images` | Pixel Pearson `r` | Mean `|Δp|` | `FG (P≥0.30)` IoU | `FG` Dice | `FG` Disagree Frac | ViT-S-only FG px | CNX-only FG px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `IR_cal100` | `100` | `0.9606` | `0.00103` | `0.8703` | `0.9307` | `0.00092` | `5,457` | `2,041` |
| `IR_val600` | `600` | `0.6035` | `0.01190` | `0.3391` | `0.5065` | `0.01367` | `482,949` | `188,884` |
| `AOS_1754` | `1,754` | `0.8054` | `0.01149` | `0.5946` | `0.7458` | `0.01196` | `897,163` | `821,375` |
| `POP_cal200` | `200` | `0.7381` | `0.02149` | `0.4728` | `0.6421` | `0.02244` | `342,444` | `25,300` |
| `POP_dev200` | `200` | `0.6881` | `0.01861` | `0.4238` | `0.5953` | `0.02077` | `221,782` | `118,445` |

*Notable diagnostic:* `IR_cal100` exhibits far higher inter-model agreement (`r=0.9606, FG Dice=0.9307`) than `IR_val600` (`r=0.6035, FG Dice=0.5065`), explaining why `cal100` weight sweeps collapse near `w=0.50–0.70` and reinforcing Stage 11.9's warning on `cal100` representativeness.

---

## 3. ForestPersonsIR `val600` — Experiments 1–7 & 10 CTRL

All arms were evaluated at the fixed `16C.7` `a64` operating preset (`mask_thr=0.30, min_area=64, score_agg=p90, thr=0.99`) with `cal100`-selected fusion weights/floors recorded in [`dev_fold_selected_params.csv`](stage_11_12b/dev_fold_selected_params.csv) (note: `cal100` selected `w=0.50` for `E6a`, making it identical to `E6b`, and `w=0.70` for both `E3` and `E5`, making their `val600` boxes identical). Full table: [`ir_val600_experiments_1_to_10.csv`](stage_11_12b/ir_val600_experiments_1_to_10.csv).

| Exp ID | Method | `R25` | `R50` | `R75` | `P50` | `F1@50` | `FP50/img` | Budget `≤0.425` | `AP` | `AP50` | `AP75` | `ctr_err (px)` | `mIoU` |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `E1_vits_only` | ViT-S `16C.7` (Frozen) | `0.9917` | `0.9550` | `0.8733` | `0.7569` | `0.8445` | `0.3067` | Yes | `0.6673` | `0.9237` | `0.7938` | `1.147` | `0.8723` |
| `E1_convnext_only` | ConvNeXt-Tiny (`11.5`) | `0.9883` | `0.9400` | `0.8833` | `0.7705` | `0.8468` | `0.2800` | Yes | `0.6808` | `0.9134` | `0.8265` | `1.174` | `0.8779` |
| `E2_det_nms_union` | Det NMS Union (`0.50`) | `0.9917` | `0.9600` | `0.8850` | `0.6882` | `0.8017` | `0.4350` | **No** | `0.6873` | `0.9384` | `0.8219` | `1.183` | `0.8736` |
| `E3_wbf` | WBF (`w=0.70`) | `0.9917` | `0.9600` | `0.8833` | `0.7609` | `0.8489` | `0.3017` | Yes | `0.6826` | `0.9404` | `0.8158` | `1.136` | `0.8736` |
| `E4_vits_primary_cnx_rescue` | ViT-S Primary + CNX Rescue | `0.9900` | `0.9567` | `0.8850` | `0.7312` | `0.8289` | `0.3517` | Yes | `0.6778` | `0.9288` | `0.8061` | `1.118` | `0.8763` |
| `E5_cnx_loc_refine` | CNX Loc-Refine (`w=0.70`) | `0.9917` | `0.9600` | `0.8833` | `0.7609` | `0.8489` | `0.3017` | Yes | `0.6769` | `0.9356` | `0.8098` | `1.136` | `0.8736` |
| **`E6a/E6b`** | **FP32 Prob Blend (`50/50`)** | `0.9900` | **`0.9567`** | **`0.8967`** | **`0.8130`** | **`0.8790`** | **`0.2200`** | **Yes** | **`0.6872`** | `0.9338` | **`0.8344`** | **`1.118`** | `0.8767` |
| `E6c_prob_geom_mean` | FP32 Prob Geom-Mean | `0.9883` | `0.9450` | `0.8767` | `0.8182` | `0.8770` | `0.2100` | Yes | `0.6710` | `0.9220` | `0.8057` | `1.118` | `0.8742` |
| **`E6d_prob_max`** | **FP32 Prob Max** | `0.9917` | **`0.9633`** | **`0.8967`** | `0.7101` | `0.8175` | `0.3933` | Yes | **`0.7078`** | **`0.9496`** | **`0.8459`** | `1.122` | **`0.8787`** |
| `E7_selective_low_conf` | Selective Low-Conf (`<0.985`) | `0.9917` | `0.9550` | `0.8733` | `0.7299` | `0.8274` | `0.3533` | Yes | `0.6673` | `0.9237` | `0.7938` | `1.147` | `0.8723` |
| `E7b_selective_probmap` | Selective ProbMap (`0.05..0.70`) | `0.9900` | `0.9550` | `0.8900` | `0.7530` | `0.8420` | `0.3133` | Yes | `0.6747` | `0.9273` | `0.8207` | `1.118` | `0.8744` |
| `E10_CTRL_agree_only` | **CTRL:** Agree Only (`IoU≥0.30`) | `0.9883` | `0.9567` | `0.8817` | `0.8606` | `0.9061` | `0.1550` | Yes | `0.6882` | `0.9394` | `0.8193` | `1.147` | `0.8752` |

**In-domain IR takeaways:**
- **`E6a/E6b` (50/50 FP32 Prob Blend)** is the strongest balanced in-domain IR fusion method: it **cuts `FP50/img` by `−0.0867` (`184 → 132` FPs, `71` suppressed / `19` added; `p_holm = 0.0032`)**, preserves recall (`0.9567` vs `0.9550`, `p_holm = 1.000`), lifts **`AP75` by `+4.06 pp` (`0.7938 → 0.8344`)** (`+0.78 pp` above standalone ConvNeXt-Tiny `0.8265`), and boosts **`F1@50` by `+3.45 pp` (`0.8445 → 0.8790`)**.
- **`E6d` (FP32 Prob Max)** achieves the highest ranked metrics across all experiments (`R50=0.9633`, `AP=0.7078`, `AP50=0.9496`, `AP75=0.8459`, `mIoU=0.8787`, `R20=0.9812`, `0` ViT-S TPs lost) while staying below `0.425` (`FP50=0.3933`, though `+52` net FPs vs ViT-S).
- **`E2` (NMS Union)** exceeds the `0.425` budget (`FP50=0.4350`, `F1@50=0.8017`). **`E4` Rescue** and **`E7` Selective Low-Conf** significantly *increase* FP50 (`+0.0450` / `+0.0467`, `p_holm=0.0032`) with negligible recall change (`+0.0017` / `0.0`).
- **Diagnostic contrast (`E10 CTRL` vs. Stage 11.12A `C18`):** Whereas **cross-modal** RGB–thermal strict-AND in Stage 11.12A collapsed occluded AOS recall (`0.9844 → 0.1615`), **same-modality** thermal–thermal agreement (`E10 CTRL`) on IR `val600` preserves recall (`0.9567` vs `0.9550`) while **halving FP50 (`0.3067 → 0.1550`, `−91` net FPs, `p_holm = 0.0032`, `F1@50 = 0.9061`)**. It remains strictly a diagnostic control.

Visibility & sequence breakdown ([`ir_val600_visibility_and_sequence.csv`](stage_11_12b/ir_val600_visibility_and_sequence.csv)): on `seq_052` (the highest-FP sequence), `E6a/E6b` cut FP/img `0.695 → 0.505` and `E10 CTRL` cut it to `0.335`; on heavy occlusion `R100`, `E6a/E6b` dipped slightly vs ViT-S (`0.8571 → 0.8163`), whereas `E6d Prob Max` held `R100=0.8571` and lifted `R20=0.9812 / R40=0.9802`.

---

## 4. Real AOS `Zenodo 4024677` (`40` non-TEST vps, `6`-fold LOSO) — Orders `E8` vs `E9` & `E10 CTRL`

Exact frozen baseline `E1_vits_only` reproduced verbatim under **both** historical conventions: `FROC25=0.9948`, `LOSO_R25_micro [a64]=0.9844`, `LOSO_R25_macro [ref]=0.9750`, `FP25=0.3333`, `empty_FP=0.0000` (`O1–O6` + empty `F8/F10`). Full table: [`aos_40vp_experiments_1_to_10.csv`](stage_11_12b/aos_40vp_experiments_1_to_10.csv).

| Exp ID | Order | `R25 micro` | `R25 macro` | `P25` | `F1@25` | `FP25` | Budget `≤0.425` | `empty_FP` | `FROC25` | `AP50` | `AP25` | `mIoU25` |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| **`E1_vits_only`** | **Single MV (Frozen)** | **`0.9844`** | **`0.9750`** | `0.9498` | **`0.9668`** | `0.3333` | **Yes** | **`0.0000`** | **`0.9948`** | **`0.3143`** | `0.9837` | `0.5052` |
| `E1_convnext_only` | Single MV (`11.5`) | `0.9688` | `0.9550` | `0.9442` | `0.9563` | `0.3667` | Yes | `0.0833` | `0.9844` | `0.1141` | `0.9748` | `0.4651` |
| `E8a_mv_then_nms` | `Order 2 (MV→Fuse)` | `0.9792` | `0.9667` | `0.9353` | `0.9567` | `0.4333` | **No** | `0.0833` | `0.9948` | `0.1349` | `0.9818` | `0.4699` |
| `E8b_mv_then_wbf` | `Order 2 (MV→Fuse)` | `0.9844` | `0.9750` | `0.9356` | `0.9594` | `0.4333` | **No** | `0.0667` | `0.9896` | `0.2362` | `0.9847` | `0.4900` |
| `E8c_mv_then_rescue` | `Order 2 (MV→Fuse)` | `0.9844` | `0.9750` | `0.9498` | `0.9668` | `0.3333` | Yes | `0.0000` | `0.9948` | `0.2121` | `0.9838` | `0.4881` |
| `E8d_mv_then_loc_refine` | `Order 2 (MV→Fuse)` | `0.9844` | `0.9750` | `0.9498` | `0.9668` | `0.3333` | Yes | `0.0000` | `0.9948` | `0.2121` | `0.9837` | `0.4881` |
| `E8e_mv_then_selective` | `Order 2 (MV→Fuse)` | `0.9844` | `0.9750` | `0.9498` | `0.9668` | `0.3333` | Yes | `0.0000` | `0.9948` | `0.3143` | `0.9836` | `0.5052` |
| `E9a_perview_prob_w_then_mv` | `Order 1 (Fuse→MV)` | `0.9792` | `0.9774` | `0.9447` | `0.9616` | `0.3667` | Yes | `0.0000` | `0.9844` | `0.2575` | `0.9792` | `0.5004` |
| `E9b_perview_prob50_then_mv` | `Order 1 (Fuse→MV)` | `0.9740` | `0.9741` | `0.9444` | `0.9590` | `0.3667` | Yes | `0.0000` | `0.9792` | `0.2397` | `0.9741` | `0.4942` |
| `E9b2_perview_geom_then_mv` | `Order 1 (Fuse→MV)` | `0.9896` | `0.9883` | `0.9406` | `0.9645` | `0.4000` | Yes | **`0.2500`** | `0.9948` | `0.1453` | `0.9855` | `0.4696` |
| `E9b3_perview_max_then_mv` | `Order 1 (Fuse→MV)` | `0.9635` | `0.9567` | `0.9391` | `0.9512` | `0.4000` | Yes | `0.0000` | `0.9792` | `0.2932` | `0.9704` | `0.5136` |
| `E9f_perview_selective_then_mv` | `Order 1 (Fuse→MV)` | `0.9740` | `0.9683` | **`0.9541`** | `0.9639` | **`0.3000`** | Yes | `0.0000` | `0.9844` | `0.2590` | `0.9823` | `0.4966` |
| `E9c_perview_wbf_then_mv` | `Order 1 (Fuse→MV)` | `0.9844` | `0.9808` | `0.9450` | `0.9643` | `0.3667` | Yes | `0.0000` | `0.9896` | `0.2305` | `0.9780` | `0.4907` |
| `E9d_perview_loc_refine_then_mv` | `Order 1 (Fuse→MV)` | `0.9792` | `0.9717` | `0.9307` | `0.9543` | `0.4667` | **No** | `0.0667` | `0.9896` | `0.2282` | `0.9829` | `0.4894` |
| `E9e_perview_rescue_then_mv` | `Order 1 (Fuse→MV)` | `0.9792` | `0.9717` | `0.9447` | `0.9616` | `0.3667` | Yes | `0.0000` | `0.9896` | `0.2124` | `0.9777` | `0.4872` |
| `E10_CTRL_agree_only` | **CTRL:** Agree (`IoU≥0.25`) | `0.9792` | `0.9717` | `0.9353` | `0.9567` | `0.4333` | **No** | `0.1000` | `0.9896` | `0.2279` | `0.9766` | `0.4899` |

**AOS negative / trade-off findings:**
- **ConvNeXt-Tiny pulls AOS `AP50` down in both orders:** standalone ConvNeXt-Tiny has `AP50=0.1141` vs ViT-S `0.3143` (scene mean `0.1931 vs 0.3667`, `p_exact=0.03125`, `p_holm=0.0032`). Every fusion variant decreases pooled `AP50` (`0.1349–0.2932`, except `E8e` which leaves ViT-S untouched at `0.3143`).
- **`E9b2 (Geom-Mean)` empty-forest warning:** while reaching `R25m=0.9896 / R25M=0.9883`, LOSO calibration lowered its threshold to `0.99245` on folds `O1/O5/O6`, triggering `F10_FP=1.0000` (`empty_FP=0.2500`) and collapsing `AP50` to `0.1453`. It is **unsafe** for SAR deployment.
- **Order comparison (`E9c WBF→MV` vs `E8b MV→WBF`):** `Order 1` rescued `+2` TPs on `O5` (`0.85 → 0.95`) and stayed inside budget (`FP25=0.3667, empty_FP=0.0000` vs `E8b` `0.4333, 0.0667`), **but** all paired `R25/FP25/F1` differences are NS (`p_exact=1.0`, `p_holm=0.703–0.898`), while `Order 1` had slightly lower scene `AP50` (`0.2843 vs 0.2897`, `p_exact=0.1875`, bootstrap `p_holm=0.0472`).
- **`E9f (Selective Prob)`** was the only fusion method to lower AOS `FP25` (`0.3333 → 0.3000`, `empty_FP=0.0000`), but lost `2` TPs (`R25m=0.9740`, `p_exact=1.0`) and `AP50` (`0.2590`).

---

## 5. Authorized `POP dev200` Transfer (Zero-Shot `a64` & `cal200` Recalibration)

Severe flight-driven domain shift persists on `POP dev200` (`F15/F16`, `542` GT; [`pop_dev200_experiments_1_to_10.csv`](stage_11_12b/pop_dev200_experiments_1_to_10.csv)):

- **Zero-Shot `a64` (`thr=0.99`):** `E6a/E6b` (50/50 FP32 Prob Blend) nearly **halved `FP50/img` (`2.900 → 1.510`, `−278` net FPs, `p_holm=0.0020`)** while slightly lifting `R50` (`0.1587 → 0.1771`, `p_holm=0.0024`), `F1@50` (`0.1424 → 0.2043`), and `AP` (`0.0468 → 0.0616`). Standalone `ConvNeXt-Tiny` outperformed `ViT-S` on `POP` (`R50=0.1956 vs 0.1587, p_holm=0.0020`, `FP50=2.200 vs 2.900, p_holm=0.0020`). Zero ZS arms met the `0.425` FP budget.
- **`cal200` (`F13/F14 → F15/F16`) Recalibration:** Only **standalone `E1_convnext_only`** stayed inside `0.425 FP/image` (`FP50=0.3150`, `R50=0.1771`, `P50=0.6038`, `F1@50=0.2739`, `thr=0.999194`). Every fusion arm exceeded `0.425` (`0.815–1.180`).

---

## 6. Paired Bootstrap & Exact Sign-Flip Summary (`80` Tests, `23` Holm-Significant)

Full table: [`paired_bootstrap_holm_ci.csv`](stage_11_12b/paired_bootstrap_holm_ci.csv) (`B = 5,000` paired resamples, exact two-sided sign-flip for `n = 6` scenes where minimum achievable `p_exact = 0.03125`):

- **Significant IR `val600` (`n=600`, family=8):** `E6a/E6b − ViT-S` `FP50` `−0.0867` (`[−0.1233, −0.0533]`, **`p_holm=0.0032`**); `E10 CTRL − ViT-S` `FP50` `−0.1517` (**`p_holm=0.0032`**); `E4 Rescue` / `E7 Sel` `FP50` `+0.0450 / +0.0467` (worse, **`p_holm=0.0032`**); **all IR recall deltas NS after Holm** (`CNX − ViT-S` `−0.0150`, raw `p=0.0428`, **`p_holm=0.3423`**).
- **Significant `POP dev200` ZS (`n=200`, family=5):** `CNX − ViT-S` `R50 +0.0313` / `FP50 −0.700` (**`p_holm=0.0020`**); `E6b − ViT-S` `R50 +0.0150` (**`p_holm=0.0024`**) / `FP50 −1.390` (**`p_holm=0.0020`**); `E10 CTRL` `FP50 −1.365` (**`p_holm=0.0020`**, `R50` NS `p_holm=0.3355`).
- **AOS (`n=6` scenes / `n=30` positive vps, family=8):** **Zero** recall, FP25, or F1 contrasts reach significance (`p_exact = 0.50–1.00`, `p_holm = 0.589–1.000`). On scene `AP50`, `CNX − ViT-S` (`−0.1736`, **`p_exact=0.03125`**, `p_holm=0.0032`) is clearly worse; the fusion arms' `AP50` drops (`−0.0468` to `−0.0972`) show bootstrap `p_holm=0.0032–0.0096` **with conservative exact sign-flip `p_exact=0.0625–0.1250`** (reported explicitly to avoid over-claiming on `n=6`).

---

## 7. Answers to Research Questions & Frozen-Winner Decision

- **RQ1 (Localization vs. Recall):** **YES for in-domain single-frame IR (`E6a/E6b`, `E6d`)**, where FP32 prob blending lifts `AP75` from `0.7938 → 0.8344` (`+4.06 pp`) and cuts `FP50` by `28%` (`−0.0867`, `p_holm=0.0032`) while maintaining recall (`0.9567`); **NO for zero-shot AOS**, where ConvNeXt-Tiny lowers `AP50` in every fusion variant (`−4.7` to `−17.9 pp`).
- **RQ2 (Low CKA → Detection Gains):** **Partially.** Complementary FP32 maps produce real FP suppression and localization gains on `IR val600` (`E6a/E6b`, `E6d`) and `POP dev200` ZS (`E6b` `−1.39 FP50/img`), **not** on `AOS 40-vp` multi-view consensus where ViT-S is already near ceiling (`0.9844/0.9750/0.0000`).
- **RQ3 (Fusion Order):** **Inconclusive on `R25`/`FP25` (`p_exact=1.0`).** `Order 1 (Fuse→MV)` (`E9c/E9a/E9b/E9f`) keeps `empty_FP=0.0000` and stays inside `0.425 FP` while rescuing `O5`, whereas `Order 2 (MV→Fuse)` box unions (`E8a/E8b`) breach `0.425` (`0.4333`) and `E8c/E8d` degrade `AP50` to `0.2121`.
- **Frozen-Winner Decision:** **`frozen_winner_changed = false`.** Retain **`DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)`** as the primary frozen AOS / zero-shot Pareto winner (`0.9948 / 0.9844 micro / 0.9750 macro / 0.3333 FP / 0.0000 empty FP / 33.6 ms/img`). Document **`E6a/E6b` (50/50 FP32 Prob Blend)** as an optional **in-domain IR single-frame fusion profile** (`+19.8 ms/img`, `−28% FP50`, `+4.06 pp AP75`).

---

## 8. Deliverables & Governance Verification

- **CSVs & JSON (`docs/publication/stage_11_12b/`):** `checkpoint_and_alignment_audit.csv`, `ir_val600_experiments_1_to_10.csv`, `ir_val600_visibility_and_sequence.csv`, `aos_40vp_experiments_1_to_10.csv`, `aos_40vp_per_scene_and_order.csv`, `pop_dev200_experiments_1_to_10.csv`, `fp_suppression_and_loc_decomposition.csv`, `dev_fold_selected_params.csv`, `paired_bootstrap_holm_ci.csv`, `stage_11_12b_summary.json`.
- **8 Visually Verified Local Figures (outside Git):** `01_architecture_diagram_stage11_12b.png` through `08_aos_probmap_and_fusion_overlay_gallery.png`.
- **Workbook:** `LogXY_Publication_Benchmark_Stage11_12B.xlsx` (`102` sheets, outside Git; all `11` prior workbooks preserved byte-identically).
- **Code & Tests:** `src/forestpersons/stage11_12b_convnext_vits_fusion.py`, `scripts/run_stage11_12b_convnext_vits_fusion.py`, `configs/publication/stage_11_12b_convnext_vits_fusion.json`, `tests/test_stage11_12b_convnext_vits_fusion.py`.
- **Next Gate:** Stopped awaiting explicit researcher approval before **Stage 11.12C (`ViT-L SAT-493M + ViT-S Thermal Ensemble`)**. Do **not** start `11.12C–11.12E` or `11.13` automatically.
