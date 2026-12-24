# Stage 11.12A — DINOvTree-Assisted RGB–Thermal Geometric Multi-View Fusion

**Date:** December 24, 2026  
**Status:** `COMPLETED_AWAITING_APPROVAL`  
**Owner:** Canberk Kandemir (independent local execution on Apple M4 MPS, exact FP32; zero retraining, zero large downloads)  
**Online W&B Run:** [`pjph63cd`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pjph63cd) (`group=publication_stage_11_12a_dinovtree_multiview_fusion`; aggregate metrics, 4 tables, 2 native bar charts)  
**Cumulative Publication Workbook:** `LogXY_Publication_Benchmark_Stage11_12A.xlsx` (`94` sheets = `87` untouched Stage 11.10 sheets + `7` new Stage 11.12A sheets, stored outside Git)  
**Preserved Artifacts (byte-identical):** All `10` prior workbooks (`116-sheet` `0d78e120...` through `87-sheet` `Stage 11.10` `ea3357df...`), frozen bibliographies (`docs/literature/references.bib` = `225`, `docs/publication/references.bib` = `237`), and all historical checkpoints.  
**Protected Split Status:** `ForestPersonsIR test1376`, `ForestPersons test.json`, AOS `F0–F7, F9, F11`, `POP protected_test900.json`, and `AIResQ_Benchmark.zip` remained **strictly locked and unaccessed**.  
**Frozen Winner Decision:** **`frozen_winner_changed = false`**. Do **not** promote DINOvTree-assisted RGB fusion over the frozen thermal winner (`vits16_pseudo_16c7`, `min_area=64`) or MR-28 `F-P2b (LoRA FCOS)`. Stopped awaiting researcher review before **Stage 11.13 (Submission and Peer Review)**.

---

## 1. Executive Summary & Scientific Verdict

Stage 11.12A tests whether forest-fine-tuned **`DINOvTree-B Quebec Trees + DinoUNetInspired`** (Stage 11.4, which cut RGB `eval200` `FP50` by `−0.1200, p = 0.000` and raised `AP50` `+16.59 pp`) adds complementary value as an **RGB branch and false-positive reduction module** paired with our frozen thermal winner **`DINOv3 ViT-S/16 Web + DinoUNetInspired (Phase 16C.7, min_area=64)`** under canonical **MR-25** geometric multi-view consensus.

**Clear scientific verdict — trade-off / does *not* beat existing winners:**

1. **No statistically supported recall or FP improvement over frozen thermal baseline `A`:** On `Zenodo 4024677` (`40` non-TEST viewpoints, `192` GT across `O1–O6` + `10` empty `F8/F10`), `E: DINOvTree [P2b Rescue, 0.60]` achieved `LOSO R25_micro = 0.9896` (`+1 TP` vs `A`), `LOSO R25_macro = 0.9833` (`+0.83 pp`), `AP50 = 0.3492` (`+3.49 pp`), **while adding `+1 FP`** (`FP25: 0.3333 → 0.3667`, `p_holm = 1.000` on both `R25` and `FP25`). All three dev-fold-tuned confidence/probability-map refinement modules (`I1`, `I2`, `I3`) yielded **`0` net FP suppression** against `A`'s already-tight `0.3333` FP/image and `0.0000` empty-forest FP.
2. **Significantly trails existing RGB `LoRA Full-MVR FCOS` (`B`) on strict localization (`AP50`):** Under identical `P2b Rescue` and `P2b WBF` fusion, `DINOvTree-B QT` **significantly underperformed `LoRA FCOS` on `AP50`** across all `6/6` positive scenes (`0.3492 vs 0.5558`, scene `Δ = −0.2033, p_exact = 0.03125, p_holm = 0.0008` on `P2b Rescue`; `0.3610 vs 0.5847`, scene `Δ = −0.2164, p_exact = 0.03125, p_holm = 0.0008` on `P2b WBF`). Visual inspection (`Fig 07`) exposes the root cause: the Stage 11.4 dense box-mask RGB decoder merges clustered standing/lying people into large saturated blobs (`prob = 1.00`) on low-resolution `512×512` AOS imagery, whereas `F8` empty forest stays completely clean (`max prob = 0.01`).
3. **Forest-specific pretraining (`E` vs `D`, matched `0.60/64/mean` rule) is mixed and order-dependent:** Under `Order 2 (P2b Rescue)`, generic **`ViT-B Web` (`D`) edged `DINOvTree-B QT` (`E`) on `AP50`** (`0.3739 vs 0.3492`, scene `Δ = −0.0280, p_holm = 0.0084`, `p_exact = 0.125`), with identical recall (`0.9896 / 0.9833`) and FP (`0.3667`). Under `Order 1 (P1 Pre-MV Loc)`, `DINOvTree` (`H`) edged `ViT-B Web` on `AP50` (`0.4967 vs 0.4366`, scene `Δ = +0.0502, p_holm = 0.0256`, `p_exact = 0.125`), but violated the `0.425` FP budget (`0.4667`) and introduced empty-forest FPs (`0.0667`).
4. **Fusion order trade-off confirmed:** `Order 2 (MV → MM, P2b/P2a)` preserves recall (`0.9844–0.9896`), `0.0000` empty-forest FP, and the `≤ 0.425` FP budget. `Order 1 (MM → MV, P1)` lifts `AP50` (`+0.105–0.124`, `p_holm ≤ 0.0076`) **only by violating the `0.425` FP budget (`0.4667–0.5333`) and losing recall/F1** (`F_p1 − E_p2b` viewpoint `F1@25 Δ = −0.0212, p_holm = 0.0008`). Joint clustering (`P3`) collapsed recall (`0.6875–0.6979`) and breached FP budget (`0.5333–0.5667`).
5. **Crucial safeguard validated — strict cross-modal agreement destroys SAR recall:** Requiring `RGB ∧ Thermal` agreement (`CTRL_strict_and_agree`, `IoU ≥ 0.25`) collapsed `LOSO R25_micro` from **`0.9844 → 0.1615`** (`159/189` thermal TPs lost!) and `LOSO R25_macro` from **`0.9750 → 0.2081`** (`Δ = −0.7669, p_exact = 0.03125, p_holm = 0.0028`, `0/6` scene wins). Absent RGB detection must **never** be treated as a false positive under vegetation occlusion.

---

## 2. Exact Baseline Distinction & Verified Checkpoints

Every AOS evaluation reports **both** baseline conventions side-by-side from identical unmodified canonical MR-25 thermal predictions (`dino_unet_pseudo_16c7`, `mask=0.30, min_area=64, p90, conf_floor=0.50, rescue_thr=0.995, N=16, R=5.5, center_scale, baseline_length_scale=0.65`):

- **Selected `a64` micro-pooled (`Stages 11.8–11.10`):** `FROC25@0.425 = 0.9948` (`0.99479`), **`LOSO_R25_micro = 0.9844` (`189/192` pooled TP)**, `LOSO_FP25 = 0.3333` (`10/30`), `empty_FP = 0.0000`, `AP50 = 0.3143`.
- **Historical `MR-25` macro-averaged (`MR-25/MR-28`):** `FROC25@0.425 = 0.9948` (`0.99479`), **`LOSO_R25_macro = 0.9750` (mean of 6 scene recalls `O1–O6`)**, `LOSO_FP25 = 0.3333`, `empty_FP = 0.0000`, `AP50 = 0.3143`.

Verified checkpoint provenance ([`checkpoint_provenance.csv`](stage_11_12a/checkpoint_provenance.csv)):

| Component | Checkpoint | SHA-256 | Trainable Params | M4 MPS Latency (`564 / int40 / dsA432`) |
|---|---|---|---:|---|
| Thermal Winner `16C.7` | `outputs/phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt` | `2fede9b939e6...` | `2,924,281` | `25.77 ms/img` (MR-25 cache) |
| RGB Control `D` (`ViT-B Web`) | `outputs/stage11_4_dinovtree_investigation/checkpoints/rgb_vitb_web_base.pt` (backbone `9a21ac3d...`) | `4a199d181337...` | `3,120,889` | `46.33 / 46.35 / 45.98 ms/img` |
| RGB Candidate `E–I` (`DINOvTree-B QT`) | `outputs/stage11_4_dinovtree_investigation/checkpoints/rgb_dinovtree_qt_base.pt` (`dinovtreeb_quebectrees.pth` `3ca1cae2...`, `211/211` Meta→HF) | `c06871c71b0f...` | `3,120,889` | `45.91 / 46.54 / 48.11 ms/img` |

To isolate forest-specific pretraining from Stage 11.4 threshold selection, both `ViT-B Web` and `DINOvTree-B QT` were evaluated primarily under the **matched canonical RGB rule (`mask_thr=0.60, min_area=64, mean`)**, with native Stage 11.4 (`0.70/64/p90` for Web) and low-threshold (`0.30/64/mean` for DINOvTree) sensitivity arms logged separately.

---

## 3. Unimodal Baselines (Separate Table, `Zenodo 4024677`)

Source: [`unimodal_baselines.csv`](stage_11_12a/unimodal_baselines.csv). All standalone RGB detectors fail to satisfy both recall and FP budget on AOS raw/integral imagery (`FROC25 ≤ 0.1354`, `AP50 ≤ 0.0376`).

| Baseline | Modality / Repr. | `R25 micro` | `R25 macro` | `AP50` | `FROC25` | `FP25` | `empty_FP` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Th: Single-View ViT-S 16C.7` | Thermal / 1-view | 0.8229 | 0.8352 | 0.3264 | 0.8229 | 0.3667 | 0.4833 |
| **`A: Th MR-25 ViT-S 16C.7`** | **Thermal / MV-16** | **0.9844** | **0.9750** | **0.3143** | **0.9948** | **0.3333** | **0.0000** |
| `RGB: LoRA FCOS [Int-16]` | RGB / Integral-16 | 0.0365 | 0.0436 | 0.0139 | 0.0469 | 0.4333 | 0.1500 |
| `RGB: Frozen FCOS [Int-16]` | RGB / Integral-16 | 0.0313 | 0.0360 | 0.0127 | 0.0365 | 0.3667 | 0.2000 |
| `RGB: ViT-B Web U-Net [MV-16]` | RGB / MV-16 | 0.0521 | 0.0457 | 0.0376 | 0.0573 | 0.5333 | 0.0000 |
| `RGB: ViT-B Web U-Net [Int-16]` | RGB / Integral-16 | 0.0417 | 0.0454 | 0.0107 | 0.0469 | 0.5333 | 0.0000 |
| `RGB: DINOvTree QT U-Net [MV-16]` | RGB / MV-16 | 0.0938 | 0.0929 | 0.0282 | 0.1354 | 0.5333 | 0.0000 |
| `RGB: DINOvTree QT U-Net [Int-16]` | RGB / Integral-16 | 0.0365 | 0.0409 | 0.0138 | 0.0365 | 0.6000 | 0.0000 |

Notice `DINOvTree-B QT` achieved the **highest standalone RGB multi-view recall (`R25m = 0.0938, FROC25 = 0.1354, empty_FP = 0.0000`)** among all 4 RGB branches — confirming genuine forest-domain RGB sensitivity — yet still falls far short of thermal MR-25 (`0.9844`) and breaches the `0.425` FP budget standalone.

---

## 4. Controlled Multi-View + Multi-Modal Systems (`A–I`, `Zenodo 4024677`)

Source: [`main_systems_A_to_I.csv`](stage_11_12a/main_systems_A_to_I.csv) and [`fp_suppression_decomposition.csv`](stage_11_12a/fp_suppression_decomposition.csv).

| System | Order | `R25 micro` (`Δ vs A`) | `R25 macro` (`Δ vs A`) | `AP50` | `FROC25` | `FP25` (`OK?`) | `empty_FP` | `TP+ / Lost / ΔFP` | `Loc+ / Loc−` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`A: Thermal ViT-S MR-25 (Frozen)`** | Thermal | **0.9844** (`—`) | **0.9750** (`—`) | 0.3143 | **0.9948** | **0.3333** (`✓`) | **0.0000** | `0 / 0 / 0` | `0 / 0` |
| **`B: LoRA FCOS [P2b Rescue]`** | `MV→MM` | **0.9896** (`+0.0052`) | **0.9883** (`+0.0133`) | **0.5558** | **0.9948** | **0.3333** (`✓`) | **0.0000** | `+2 / 1 / 0` | `115 / 4` |
| `B: LoRA FCOS [P2b WBF]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9883 (`+0.0133`) | 0.5847 | 0.9948 | 0.4000 (`✓`) | 0.0000 | `+2 / 1 / +2` | `116 / 4` |
| `B: LoRA FCOS [P1 Pre-MV Loc]` | `MM→MV` | 0.9583 (`−0.0261`) | 0.9541 (`−0.0209`) | 0.9080 | 0.9688 | 0.4667 (`✗`) | 0.0000 | `0 / 5 / +4` | `152 / 17` |
| `C: Frozen FCOS [P2b Rescue]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9883 (`+0.0133`) | 0.5305 | 0.9948 | 0.3333 (`✓`) | 0.0000 | `+2 / 1 / 0` | `108 / 3` |
| `D: ViT-B Web [P2b Rescue, 0.60]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9833 (`+0.0083`) | 0.3739 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `+1 / 0 / +1` | `21 / 3` |
| `D: ViT-B Web [P2b Rescue, nat0.70]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9833 (`+0.0083`) | 0.3634 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `+1 / 0 / +1` | `20 / 4` |
| `D: ViT-B Web [P2b WBF, 0.60]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9833 (`+0.0083`) | 0.3799 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `+1 / 0 / +1` | `22 / 3` |
| `D: ViT-B Web [P2a MV-RGB Rescue]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9833 (`+0.0083`) | 0.4796 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `+1 / 0 / +1` | `63 / 6` |
| `D: ViT-B Web [P1 Pre-MV Loc]` | `MM→MV` | 0.9792 (`−0.0052`) | 0.9674 (`−0.0076`) | 0.4366 | 0.9896 | 0.3667 (`✓`) | 0.0000 | `0 / 1 / +1` | `76 / 3` |
| `D: ViT-B Web [P3 Joint]` | `Joint` | 0.6875 (`−0.2969`) | 0.6583 (`−0.3168`) | 0.4355 | 0.6979 | 0.5333 (`✗`) | 0.0000 | `+1 / 58 / +6` | `52 / 17` |
| `E: DINOvTree [P2b Rescue, 0.60]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9833 (`+0.0083`) | 0.3492 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `+1 / 0 / +1` | `26 / 7` |
| `E: DINOvTree [P2b Rescue, 0.30]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9833 (`+0.0083`) | 0.3459 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `+1 / 0 / +1` | `29 / 4` |
| `E: DINOvTree [P3 Joint]` | `Joint` | 0.6979 (`−0.2865`) | 0.6651 (`−0.3100`) | 0.3899 | 0.7292 | 0.5667 (`✗`) | 0.0000 | `+1 / 56 / +7` | `57 / 30` |
| `F: DINOvTree [P2b Rescue, dev]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.3123 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `0 / 0 / +1` | `0 / 0` |
| `F: DINOvTree [P2a MV-RGB Rescue]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.4926 | 0.9948 | 0.3667 (`✓`) | 0.0000 | `0 / 0 / +1` | `77 / 16` |
| `F: DINOvTree [P1 Pre-MV Rescue]` | `MM→MV` | 0.9740 (`−0.0104`) | 0.9683 (`−0.0067`) | 0.4862 | 0.9844 | 0.5333 (`✗`) | 0.0000 | `0 / 2 / +6` | `80 / 8` |
| `G: DINOvTree [P2b WBF, 0.60]` | `MV→MM` | 0.9896 (`+0.0052`) | 0.9883 (`+0.0133`) | 0.3610 | 0.9948 | 0.4000 (`✓`) | 0.0000 | `+2 / 1 / +2` | `25 / 7` |
| `G: DINOvTree [P2a MV-RGB WBF]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.5192 | 0.9948 | 0.4000 (`✓`) | 0.0000 | `0 / 0 / +2` | `72 / 17` |
| `G: DINOvTree [P1 Pre-MV WBF]` | `MM→MV` | 0.3490 (`−0.6354`) | 0.3800 (`−0.5950`) | 0.4098 | 0.4688 | 0.5333 (`✗`) | 0.0333 | `0 / 122 / +6` | `49 / 4` |
| `H: DINOvTree [P1 Pre-MV Loc]` | `MM→MV` | 0.9740 (`−0.0104`) | 0.9683 (`−0.0067`) | 0.4967 | 0.9844 | 0.4667 (`✗`) | 0.0667 | `0 / 2 / +4` | `80 / 7` |
| `H-rev: DINOvTree [P2b Post-MV Loc]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.3367 | 0.9948 | 0.3333 (`✓`) | 0.0000 | `0 / 0 / 0` | `25 / 11` |
| `H-rev: DINOvTree [P2a Post-MV Loc]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.4252 | 0.9948 | 0.3333 (`✓`) | 0.0000 | `0 / 0 / 0` | `73 / 34` |
| `I1: DINOvTree Pos-Confirm [dev]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.3124 | 0.9948 | 0.3333 (`✓`) | 0.0000 | `0 / 0 / 0` | `0 / 0` |
| `I2: DINOvTree Cond-Suppress [dev]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9750 (`0.0000`) | 0.3126 | 0.9948 | 0.3333 (`✓`) | 0.0000 | `0 / 0 / 0` | `0 / 0` |
| `I3: DINOvTree ProbMap-Aware [dev]` | `MV→MM` | 0.9844 (`0.0000`) | 0.9799 (`+0.0049`) | 0.3120 | 0.9948 | 0.3333 (`✓`) | 0.0000 | `+1 / 1 / 0` | `0 / 0` |
| *`CTRL: Strict AND Agree (IoU≥0.25)`* | *`MV→MM`* | *`0.1615` (`−0.8229`)* | *`0.2081` (`−0.7669`)* | *`0.0666`* | *`0.1667`* | *`0.4333` (`✗`)* | *`0.0000`* | *`+1 / 159 / +3`* | *`18 / 9`* |

*Note:* Size-tertile recall (`small / medium / large`, 64 GT each) for `A` is `0.9844 / 0.9844 / 0.9844`, for `E [P2b Rescue]` is `0.9844 / 1.0000 / 0.9844`, and for `B [P2b Rescue]` is `0.9688 / 1.0000 / 1.0000`. All `I1/I2/I3` dev-fold selections remained stable across `5/6` folds ([`dev_fold_selected_params.csv`](stage_11_12a/dev_fold_selected_params.csv)).

---

## 5. Paired Statistical Validation (`B = 5,000` Bootstrap + Exact Sign-Flip + Holm–Bonferroni)

Key contrasts from [`paired_bootstrap_holm_ci.csv`](stage_11_12a/paired_bootstrap_holm_ci.csv) (`84` total tests across scene `n = 6` and viewpoint `n = 30` families):

| Family | Contrast | Level | Metric | `Δ` (`A − B`) | 95% CI | `p_raw` | `p_exact` | `p_holm` | Sig? |
|---|---|---|---|---:|---|---:|---:|---:|---|
| `vs_A` | `E [P2b Rescue] − A` | `scene_n6` | `R25` | `+0.0083` | `[0.000, +0.025]` | `0.6371` | `1.0000` | `1.0000` | No |
| `vs_A` | `E [P2b Rescue] − A` | `scene_n6` | `FP25` | `+0.0333` | `[0.000, +0.100]` | `0.6371` | `1.0000` | `1.0000` | No |
| `vs_A` | `H [P1 Pre-MV Loc] − A` | `scene_n6` | `AP50` | **`+0.1242`** | `[+0.040, +0.229]` | `0.0004` | `0.0625` | **`0.0028`** | **Yes (FP>0.425)** |
| `vs_A` | `I2 [Cond-Suppress] − A` | `scene_n6` | `FP25` | `0.0000` | `[0.000, 0.000]` | `1.0000` | `1.0000` | `1.0000` | No |
| `vs_A` | `CTRL Strict AND − A` | `scene_n6` | `R25` | **`−0.7669`** | `[−0.895, −0.628]` | `0.0004` | **`0.03125`** | **`0.0028`** | **Yes (negative)** |
| `D_vs_E` | `E [DINOvTree] − D [ViT-B] P2b` | `scene_n6` | `AP50` | **`−0.0280`** | `[−0.052, −0.007]` | `0.0028` | `0.1250` | **`0.0084`** | **Yes (Web wins)** |
| `D_vs_E` | `H [DINOvTree] − D [ViT-B] P1` | `scene_n6` | `AP50` | **`+0.0502`** | `[+0.009, +0.099]` | `0.0128` | `0.1250` | **`0.0256`** | **Yes (FP>0.425)** |
| `vs_FCOS` | `E [DINOvTree] − B [LoRA FCOS] P2b` | `scene_n6` | `AP50` | **`−0.2033`** | `[−0.320, −0.111]` | `0.0004` | **`0.03125`** | **`0.0008`** | **Yes (FCOS wins)** |
| `vs_FCOS` | `G [DINOvTree] − B [LoRA FCOS] WBF` | `scene_n6` | `AP50` | **`−0.2164`** | `[−0.312, −0.133]` | `0.0004` | **`0.03125`** | **`0.0008`** | **Yes (FCOS wins)** |
| `order` | `H [P1 Pre-MV] − H-rev [P2b]` | `scene_n6` | `AP50` | **`+0.1146`** | `[+0.023, +0.215]` | `0.0076` | `0.09375` | **`0.0076`** | **Yes (FP>0.425)** |
| `order` | `F [P1 Pre-MV] − E [P2b]` | `vp_n30` | `F1_25` | **`−0.0212`** | `[−0.037, −0.008]` | `0.0004` | `—` | **`0.0008`** | **Yes (P2b wins)** |

---

## 6. Separate Benchmarks (Strict Dataset Separation)

1. **Dataset A — AOS RGB–Thermal Integral Pairs (`Zenodo 6382373` Slice A, `432` paired images, [`dataset_a_integral_results.csv`](stage_11_12a/dataset_a_integral_results.csv)):**
   - Thermal baseline `A`: `R25m = 0.6058`, `R25M = 0.6307`, `AP50 = 0.2952`, `FROC25 = 0.6473`, `FP25 = 0.2531`, `empty_FP = 0.8318`.
   - `E: DINOvTree [F_rescue]` beat `D: ViT-B Web [F_rescue]` numerically (`R25m: 0.6142 vs 0.5776`, `FROC25: 0.6482 vs 0.6045`, `FP25: 0.2593 vs 0.2963`), and **`I1/I2`** reached `R25m = 0.6186` (`R25M = 0.6465`, `FP25 = 0.2531`), matching `B: LoRA FCOS` on recall (`0.6186`) while **trailing `B` sharply on `AP50` (`0.2967 vs 0.5213`)**.
   - `CTRL_strict_and` collapsed `R25m` to `0.2346` (`FROC25 = 0.2350`).
2. **Auxiliary Unpaired ForestPersons RGB `eval200` ([`rgb_eval200_aux_diagnostics.csv`](stage_11_12a/rgb_eval200_aux_diagnostics.csv)):** Explicitly flagged **`UNPAIRED_AUXILIARY_ONLY`** (`219` GT; `vis_20=64, vis_40=69, vis_70=37, vis_100=49`, median area `14,310 px²`). Preserves exact Stage 11.4 verified numbers (`DINOvTree-B QT`: `R50=0.6575, AP50=0.6369, FP50=0.2250, FROC25=0.8356` vs `ViT-B Web`: `0.6438 / 0.4710 / 0.3450 / 0.7991`; `R20_vis = 0.4062 vs 0.4219`). Never paired with ForestPersonsIR.
3. **ForestPersonsIR `val600` Preservation ([`ir_val600_preservation.csv`](stage_11_12a/ir_val600_preservation.csv)):** Untouched frozen winner verified verbatim (`R50=0.9550, FP50=0.3067, F1@50=0.8445, AP50=0.9237, AP75=0.7938`).

---

## 7. Direct Answers to Key Scientific Questions

1. **Does DINOvTree provide complementary RGB information that improves thermal geometric consensus?** — *Minimally / non-significantly.* Standalone DINOvTree RGB beats generic ViT-B and FCOS on raw multi-view AOS recall (`0.0938`), yet when fused with the near-saturated frozen thermal winner (`0.9844 / 0.9948`), deltas are tiny and non-significant (`+1 TP, +1 FP, p_holm = 1.000`).
2. **Can it reduce false positives without sacrificing occluded-person recall?** — *No on AOS `Zenodo 4024677`.* Baseline `A` already achieves `empty_FP = 0.0000` and `10` FPs across `30` positive viewpoints (`0.3333`). None of `I1/I2/I3` reduced a single FP (`net ΔFP = 0`), while `CTRL_strict_and` sacrificed `159/189` TPs.
3. **Does it outperform existing RGB FCOS fusion branches?** — *No.* Existing `LoRA Full-MVR FCOS` (`B`) produces much tighter boxes on low-res AOS people (`AP50 0.5558 vs 0.3492`, `p_exact = 0.03125, p_holm = 0.0008`), avoiding Dino U-Net's blob-merging artifact on clustered targets.
4. **Does forest-specific pretraining help over matched generic ViT-B Web?** — *Mixed by representation and fusion order:* Negative on `P2b Rescue` `AP50` (`−0.0280, p_holm = 0.0084`), positive on `P1 Pre-MV` `AP50` (`+0.0502, p_holm = 0.0256`, but over `0.425` FP budget), positive numerically on standalone RGB multi-view (`R25m 0.0938 vs 0.0521`) and Dataset A integrals (`0.6142 vs 0.5776`).
5. **Which fusion order is more effective?** — *`Order 2 (MV → MM)` for SAR recall & FP compliance;* `Order 1 (MM → MV)` improves `AP50` (`+0.105–0.124`) only by breaching `FP25 ≤ 0.425` and lowering `F1@25`.
6. **Model selection recommendation:** **Retain frozen `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` unchanged (`frozen_winner_changed = false`).** Keep `DINOvTree-B QT` strictly as a **RGB forest canopy FP-reduction side-result** (Stage 11.4, `eval200`) and keep `MR-28 F-P2b (LoRA FCOS)` as the documented multimodal localization-recall profile within budget (`0.9883 / 0.5558 / 0.3333`).

---

## 8. Deliverables & Visual Figures (Outside Git)

- Structured CSVs & summary JSON: `docs/publication/stage_11_12a/` (`10` CSVs + `stage_11_12a_summary.json`).
- Cumulative workbook: `outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_12A.xlsx` (`94` sheets).
- `8` visually verified PNG figures under `outputs/stage11_12a_dinovtree_multiview_fusion/figures/`:
  1. `01_architecture_diagram_stage11_12a.png`
  2. `02_systems_A_to_I_recall_ap50_and_fp.png`
  3. `03_dinovtree_vs_vitb_and_fusion_orders.png`
  4. `04_fp_suppression_tp_rescue_and_loc_deltas.png`
  5. `05_per_scene_heatmap_and_dataset_a_integrals.png`
  6. `06_unimodal_rgb_and_thermal_baselines.png`
  7. `07_rgb_thermal_fused_prediction_gallery.png`
  8. `08_fp_suppression_visual_cases.png`

**Stopped after Stage 11.12A awaiting researcher review. Stage 11.13 (Submission and Peer Review) has NOT been started.**
