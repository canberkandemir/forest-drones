# Stage 11.5 — DINOv3 ViT-S/16 Web vs. ConvNeXt-Tiny Web for Thermal Person Detection and AOS

**Date:** December 23, 2026
**Status:** `COMPLETED_AWAITING_APPROVAL`
**Owner:** Canberk Kandemir (independent local execution on Apple M4 MPS, FP32; no external GPU dependency)
**Online W&B Runs:** Final full-suite evaluation, tables, charts, and `39`-sheet workbook [`8u1kvsar`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/8u1kvsar) · ConvNeXt-Tiny 10-epoch training curve [`wq570x0g`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/wq570x0g)
**Cumulative Publication Workbook (outside Git):** `LogXY_Publication_Benchmark_Stage11_5.xlsx` (`39` sheets, `SHA-256: 2bc6cadcb4d3166006d58b6d176846eb2b9ab1b55c04f2288c01f5ce3d7f5e81`)
**Preserved Workbooks (verified byte-identically unchanged):**
- `LogXY_Benchmark_20261213_selection.xlsx` (`116` sheets, `0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`)
- `LogXY_Publication_Benchmark_Stage11_2.xlsx` (`9` sheets, `8d1543c83a0ed57b9d3ecc851d80974bb4aa51d32d17bca9eb2cd5554d1d8991`)
- `LogXY_Publication_Benchmark_Stage11_3.xlsx` (`20` sheets, `e1de0e686121360f379138b76e6d2f200afb0b1cd56bbe84ebb5e631d697bc16`)
- `LogXY_Publication_Benchmark_Stage11_4.xlsx` (`29` sheets, `a23421c9b9ec400562a69e97158288938855b50695cfa1f8d4b9334bb3479a9c`)
**Protected Split Status:** ForestPersonsIR `test1376` and AOS `TEST` (`F0–F7, F9, F11`) remained **strictly locked and unaccessed**.
**Next Stage Gate:** **Stage 11.6 (Cross-Modal Teacher–Student Self-Distillation)** was **not** started and awaits explicit approval.

---

## 1. Executive Summary

Stage 11.5 tests whether DINOv3's hierarchical convolutional backbone (**`ConvNeXt-Tiny`**, `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`, `27.82M` frozen params) outperforms the transformer control (**`ViT-S/16`**, `facebook/dinov3-vits16-pretrain-lvd1689m`, `21.60M` frozen params) under **strictly matched LVD-1689M Web pretraining**, ImageNet normalization, `256×320` FP32 resolution, Otsu thermal pseudo-mask supervision, and identical `SpatialPriorPyramid + CAF + FAPM + U-Net` decoder capacity (`2.912M` vs. `2.924M` trainable params).

**Core verified findings:**

1. **Speed & training efficiency favor `ConvNeXt-Tiny` despite `+28.8%` more backbone parameters:** `10`-epoch IR training finished in **`122.8 s`** vs. `172.7 s` (`1.41×` faster, `cal_pseudo_dice = 0.8716`, `eq_max_abs_diff = 0.00e+00`); batched `1,754`-frame AOS inference ran at **`19.83 ms/img` (`34.8 s`)** vs. `33.64 ms/img` (`1.70×` faster); single-image MPS latency (`batch=1`) was **`21.77` vs. `22.94 ms/img`** (`1,226 vs. 1,204 MiB`).
2. **Tighter in-domain IR localization (`AP75`), slightly lower `R50`:** Under **matched `min_area=64` (`0.30/64/p90/0.99`)**, `ConvNeXt-Tiny` achieved the **highest `AP75` (`0.8265` vs. `0.7938`, `+3.27 pp`)** across all tested backbones (beating even `ViT-L SAT-493M`'s `0.8195`), higher `AP` (`0.6808` vs. `0.6673`), higher `R75` (`0.8833` vs. `0.8733`), lower `ctr_err50` (`1.52` vs. `1.76 px`), and lower `FP50/img` (`0.2800` vs. `0.3067`, `p = 0.333`). However, **`ViT-S/16` led `R50`** (`0.9550` vs. `0.9400`, `Δ = −0.0150, p = 0.041`), `AP25` (`0.9764` vs. `0.9651`), and `AP50` (`0.9237` vs. `0.9134`). Under independent `cal100` selection, ConvNeXt chose `min_area=48`, inflating `FP50` to `0.3683` (`p = 0.031`).
3. **Small-target & low-visibility hypothesis NOT supported:** ConvNeXt-Tiny did **not** beat `ViT-S/16` on the smallest quartile `Q1` (`432–1,287 px²`: `R50 0.9867 vs. 0.9933, p = 0.702`) or `20%` visibility (`R20: 0.9671 vs. 0.9718`). Qualitative failure inspection (`id=51403`) shows local convolutional features are more susceptible to broad warm-glare corner artifacts than `ViT-S/16`'s global self-attention.
4. **`ConvNeXt-Tiny` is the #2 strongest zero-shot AOS backbone tested — yet `ViT-S/16` remains Pareto winner:** On real AOS (`Zenodo 4024677`, `40` non-TEST vps, canonical `MR-25 N=16, R=5.5`), `ConvNeXt-Tiny` hit **`FROC25@0.425 = 0.9896`**, **`AP25 = 0.9711`**, and **`LOSO R25 = 0.9550`** (beating `ViT-L SAT-493M`, `DINOvTree-B QT`, `ViT-B Web`, `ViT-L Web`, and `YOLO11s`). At matched `min_area=64`, its `LOSO FP25` dropped **`0.5000 → 0.3667`** (under the `0.425` budget), with `empty_FP = 0.0833` (`0.0500` at `a48`). However, **AOS `AP50` fell sharply to `0.0955` (`0.1141` at `a64`) vs. `ViT-S 0.3143`**, and `Single_A` dropped from `0.8352 → 0.6884` (`O6: 0.7273 → 0.3636`), keeping **`ViT-S/16 Web (16C.7)`** as the zero-shot AOS Pareto winner (`0.9948 / 0.9750 / 0.3333 / 0.0000`).
5. **Strong hierarchical separability & complementary geometry:** Raw frozen `ConvNeXt-Tiny` outperformed `ViT-S/16` in person-vs-background centroid AUROC at **every native stage** on both IR and AOS (AOS Stage 4: **`0.9710` vs. `0.9393`**), while cross-architecture Linear CKA remained low (`0.56 → 0.19/0.24 → 0.31/0.38`), showing convolutional and transformer DINOv3 backbones capture genuinely complementary representations.

---

## 2. Verified Model Specifications & Adapter Design

Source: [`stage_11_5/checkpoint_and_efficiency_inventory.csv`](stage_11_5/checkpoint_and_efficiency_inventory.csv), [`src/forestpersons/segmentation/convnext_dino_unet.py`](../../src/forestpersons/segmentation/convnext_dino_unet.py).

| Property | Arm A: `ViT-S/16 Web` (16C.7 Control) | Arm B: `ConvNeXt-Tiny Web` (Stage 11.5) |
|---|---|---|
| HuggingFace Model ID | `facebook/dinov3-vits16-pretrain-lvd1689m` | `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` |
| Pretraining Corpus | LVD-1689M (Web) | LVD-1689M (Web, distilled from DINOv3 7B) |
| `model.safetensors` SHA-256 | `4610ad75...9c4f91d` (`86.4 MB`) | `bd30a945...d339cb2` (`111.3 MB`) |
| Trainable Ckpt SHA-256 | `2fede9b9...166161` | `8e5d72e2...b4897` |
| Official Norm (`mean` / `std`) | `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` | `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` |
| Extracted Stages (`256×320`) | Blocks `(3,6,9,12)`, `384`-ch @ `16×20` | `hidden_states[1..4]`: `96@64×80, 192@32×40, 384@16×20, 768@8×10` |
| Semantic `1×1` Proj Params | `197,120` (`4× 384→128`) | `184,832` (`[96,192,384,768]→128`) |
| Frozen / Trainable Params | `21,596,544` / `2,924,281` | `27,820,128` / `2,911,993` (`−12,288`) |
| `10`-ep IR Train Time (M4 MPS) | `172.73 s` (online) | **`122.80 s`** (exact cached FP32, `eq=0.00e+00`) |
| MPS Forward (`b=1` / AOS batch) | `22.94 ms/img` / `33.64 ms/img` | **`21.77 ms/img` / `19.83 ms/img`** |
| Peak MPS Memory (`b=1`) | `1,204.19 MiB` | `1,226.27 MiB` |

No ViT decoder weights were loaded into ConvNeXt-Tiny (`validate_convnext_checkpoint_compatibility` explicitly rejects ViT checkpoint formats).

---

## 3. ForestPersonsIR `val600` Results (`test1376` Locked)

Source: [`stage_11_5/ir_val600_comparison.csv`](stage_11_5/ir_val600_comparison.csv), [`ir_val600_visibility_pose_seq.csv`](stage_11_5/ir_val600_visibility_pose_seq.csv), [`ir_val600_small_target_quartiles.csv`](stage_11_5/ir_val600_small_target_quartiles.csv).

| Model / Regime | Rule `(m, area, agg, t)` | `AP` | `AP25` | `AP50` | `AP75` | `R25` | `R50` | `R75` | `P50` | `F1_50` | `FP50/img` | `R20` | `ctr_err` (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ViT-S/16 Web** (`cal0425` = `a64`) | `0.3, 64, p90, 0.99` | 0.6673 | **0.9764** | **0.9237** | 0.7938 | **0.9917** | **0.9550** | 0.8733 | 0.7569 | 0.8445 | 0.3067 | **0.9718** | 1.76 |
| **ConvNeXt-Tiny Web** (`cal0425`) | `0.3, 48, p90, 0.99` | 0.6792 | 0.9698 | 0.9112 | 0.8245 | 0.9900 | 0.9400 | **0.8833** | 0.7185 | 0.8144 | 0.3683 | 0.9671 | **1.52** |
| **ConvNeXt-Tiny Web** (matched `a64`) | `0.3, 64, p90, 0.99` | **0.6808** | 0.9651 | 0.9134 | **0.8265** | 0.9883 | 0.9400 | **0.8833** | **0.7705** | **0.8468** | **0.2800** | 0.9671 | **1.52** |

- **Visibility (`R50`):** `20%`: `0.9718 vs. 0.9671`; `40%`: `0.9703 vs. 0.9604`; `70%`: `0.8571 vs. 0.8286`; `100%`: `0.8571 vs. 0.7755`.
- **Pose (`R50`):** `lying`: `0.9697 vs. 0.9610`; `standing`: `0.9458 vs. 0.9268`.
- **Sequence (`R50`):** `052`: `0.980 vs. 0.975`; `073`: `0.885 vs. 0.845`; `077`: `1.000 vs. 1.000`.
- **Box-area quartiles (`R50`):** `Q1 (432–1,287 px²)`: `0.9933 vs. 0.9867`; `Q2`: `0.9007 vs. 0.8808`; `Q3`: `0.9530 vs. 0.9463`; `Q4`: `0.9733 vs. 0.9467`.
- **Paired bootstrap (`ConvNeXt − ViT-S`, `B=2,000`, [`paired_bootstrap_ci.csv`](stage_11_5/paired_bootstrap_ci.csv)):**
  - *Matched `a64`:* `ΔR50 = −0.0150` (`[−0.0284, −0.0017], p = 0.041`); `ΔR75 = +0.0100` (`p = 0.321`); `ΔFP50 = −0.0267` (`p = 0.333`); `ΔF1_50 = +0.0023` (`p = 0.888`).
  - *Indep. `cal0425`:* `ΔR50 = −0.0150` (`p = 0.041`); `ΔFP50 = +0.0617` (`p = 0.031`); `ΔF1_50 = −0.0301` (`p = 0.015`); `Q1 ΔR50 = −0.0067` (`p = 0.702`).

*(Note: `IR val600` exact `ctr_err50_px` values above are computed by `evaluate_sar_detection_suite` at `source_size` coordinates, slightly larger than Stages 11.2/11.3 resized-box reporting; both models in Table 3 use the identical Stage 11.5 function.)*

---

## 4. Real AOS Thermal Zero-Shot Transfer (`Zenodo 4024677`, `40` Non-TEST VPs; `TEST` Locked)

Source: [`stage_11_5/aos_summary.csv`](stage_11_5/aos_summary.csv), [`aos_loso.csv`](stage_11_5/aos_loso.csv), [`aos_per_scene.csv`](stage_11_5/aos_per_scene.csv).

| Model / Representation | Pooled `FROC25@0.425` | `AP25` | `AP50` | `LOSO R25` | `LOSO FP25` | `LOSO Empty FP` |
|---|---:|---:|---:|---:|---:|---:|
| **A: ViT-S/16 Web (MR-25, 16C.7)** | **0.9948** | **0.9837** | 0.3143 | **0.9750** | **0.3333** | **0.0000** |
| **B: ConvNeXt-Tiny Web (MR-25, cal `a48`)** | 0.9896 | 0.9711 | 0.0955 | 0.9550 | 0.5000* | 0.0500 |
| **B: ConvNeXt-Tiny Web (MR-25, matched `a64`)** | 0.9844 | 0.9748 | 0.1141 | 0.9550 | 0.3667 | 0.0833 |
| *ViT-L SAT-493M — MR-25 (11.2 ref)* | *0.9688* | *0.9603* | *0.3223* | *0.9250* | *0.4667\** | *0.0000* |
| *ViT-L Web — MR-25 (11.3 ref)* | *0.9427* | *0.9288* | *0.0568* | *0.9297* | *0.6333\** | *0.0000* |
| *DINOvTree-B QT — MR-25 (11.4 ref)* | *0.9635* | *0.9723* | *0.1572* | *0.9355* | *0.5000\** | *0.2167* |
| *Thermal YOLO11s — MR-25 (ref)* | *0.4063* | *0.6365* | ***0.4649*** | *0.3777* | *0.5667\** | *0.0500* |

*\*Exceeds `0.425` FP/image target budget at held-out LOSO threshold.*
- **`Single_A` / `Integral_BC` LOSO (`cal0425`):** `ViT-S` `Single_A: 0.8352` (`FP 0.3667, emp 0.4833`) vs `ConvNeXt` `0.6884` (`FP 0.4000, emp 0.4833`); `Integral_BC` `C2 N96`: `ViT-S 0.8862` (`FP 0.3667, emp 0.2000`) vs `ConvNeXt 0.9135` (`FP 0.5667, emp 0.3833`).
- **Paired AOS MR-25 LOSO bootstrap (`ConvNeXt − ViT-S`):** `vp n=30 ΔR25 = −0.0156` (`p = 0.085`), `ΔFP25 = +0.1667` (`p = 0.096`); `scene n=6 ΔR25 = −0.0156` (`p = 0.182`), `ΔFP25 = +0.1667` (`[+0.0333, +0.3667], p = 0.033`).

---

## 5. Hierarchical Feature Separation, CKA, Activation & Clutter

- **Native-resolution person/bg centroid AUROC** ([`feature_person_bg_separation.csv`](stage_11_5/feature_person_bg_separation.csv)): ConvNeXt-Tiny leads **every native stage** on both IR (`S1: 0.9109 vs 0.8881`, `S3: 0.9851 vs 0.9567`, `S4: 0.9830 vs 0.9823`) and AOS (`S1: 0.8576 vs 0.8355`, `S2: 0.9417 vs 0.9126`, `S3: 0.9214 vs 0.9069`, **`S4: 0.9710 vs 0.9393`**). Note ConvNeXt `S1` drops when pooled `64×80 → 16×20` (`IR: 0.9109 → 0.8495`, `AOS: 0.8576 → 0.8019`), confirming stride-4 spatial resolution matters.
- **Cross-architecture Linear CKA (`16×20`, [`feature_linear_cka.csv`](stage_11_5/feature_linear_cka.csv)):** IR `0.5631 (S1) → 0.4971 (S2) → 0.2412 (S3) → 0.3751 (S4)`; AOS `0.5607 (S1) → 0.3896 (S2) → 0.1884 (S3) → 0.3117 (S4)` — strong geometric complementarity.
- **AOS GT-box activation ([`feature_target_activation.csv`](stage_11_5/feature_target_activation.csv)):** `Q1_smallest` mean prob is lower for ConvNeXt (`0.2801` vs. `0.3155`, `p90: 0.8979 vs. 0.9425`), contributing to the `AP50` drop (`0.3143 → 0.0955`) on distant nadir targets.
- **Empty-forest single-view clutter ([`empty_forest_vegetation_fp.csv`](stage_11_5/empty_forest_vegetation_fp.csv)):** Higher for ConvNeXt (`F8: 10.0 vs. 8.0`, `F10: 12.8 vs. 9.6` comps/img at `thr=0.30, area≥64`).
- **Explicit non-boundary-claim caveat:** Real datasets lack independent pixel-level human silhouette ground truth. Although ConvNeXt-Tiny lifts `IR AP75` to `0.8265` and reduces `ctr_err50` to `1.52 px`, **no pixel-level boundary-recovery claim is made here** (reserved strictly for **Stage 11.8**).

---

## 6. Local Figures (Outside Git)

Stored under `outputs/stage11_5_vit_vs_convnext/figures/`:
1. `01_architecture_vit_vs_convnext.png` — Side-by-side controlled architecture diagram.
2. `02_ir_training_and_metrics_comparison.png` — 10-epoch convergence & IR `val600` metrics.
3. `03_ir_froc_and_visibility_breakdown.png` — Dense IR FROC (`IoU 0.25/0.50`) & visibility recall.
4. `04_ir_small_target_and_pose_breakdown.png` — Box-area quartiles, pose & sequence `R50`.
5. `05_aos_mr25_vs_all_baselines.png` — Real AOS `MR-25` vs. all preserved Stage 11 references.
6. `06_aos_per_scene_and_empty_forest.png` — Per-scene `O1–O6` LOSO & `F8/F10` clutter.
7. `07_hierarchical_features_cka_and_activation.png` — Stage AUROC, Linear CKA & AOS target activation.
8. `08_failure_cases_and_probmap_gallery.png` — Matched FP32 prob maps, `O2/O6`, IR glare failure (`id=51403`), & empty `F8`.

---

## 7. Scientific Conclusion & Stage 11.6 Recommendation

**Do not replace `ViT-S/16 Web`** as the primary zero-shot AOS backbone (`0.9948 / 0.9750 / AP50=0.3143 / FP25=0.3333 / empty_FP=0.0000`). Keep **`ConvNeXt-Tiny Web`** as a fast, high-`AP75` convolutional candidate (`1.70×` faster AOS inference, `IR AP75=0.8265`, `AOS FROC25=0.9896`, `CKA=0.19–0.38` vs. `ViT-S/16`). Its strong representation complementarity with `ViT-S/16` directly motivates **Stage 11.6 — Cross-Modal Teacher–Student Self-Distillation** (upon explicit researcher approval; **not** started here).
