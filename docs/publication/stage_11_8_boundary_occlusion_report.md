# Stage 11.8 — Boundary Detection and Occlusion Analysis

**Date:** December 24, 2026
**Stage:** `11.8` — Scientific Control (Non-Circular Boundary Hypothesis & Occlusion Failure Modes)
**Status:** `COMPLETED_AWAITING_APPROVAL` (explicit approval required before **Stage 11.9 — Independent Validation and Statistical Ablation**)
**Online W&B Run:** [`v19jh4x2`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/v19jh4x2) (project `logxy`, group `publication_stage_11_8_boundary_occlusion`)
**Cumulative Workbook:** `LogXY_Publication_Benchmark_Stage11_8.xlsx` (`71` sheets, `SHA-256: f76dd23a59b450b028841852795aefe1aa682945f4d0df2d4e8ceeca6b7a5f8a`; all seven prior workbooks preserved byte-identically)
**Runtime:** `1,707.52 s` (`28 m 28 s`, **zero retraining** across `9` preserved checkpoints)

> [!IMPORTANT]
> **Anti-Circularity & Evidence-Tier Separation:** Stage 11.8 **never** evaluates boundary accuracy against Otsu training pseudo-masks. All findings are strictly separated into **Tier 1** (local real-dataset mask audit), **Tier 2** (synthetic `MR-29` exact articulated silhouettes & 3D ray-voxel occlusion), and **Tier 3A/3B** (real `ForestPersonsIR val600` & `AOS Zenodo 4024677` box/component proxy diagnostics — **not** proven pixel-level real-world silhouettes). Protected `TEST` splits (`ForestPersonsIR test1376`, `AOS F0–F7, F9, F11`), Stage 11.9, and manuscript writing were **not** started or accessed.

---

## 1. Executive Summary & Scientific Verdict

1. **Dr. Davide Baroli's boundary-recovery hypothesis is strongly confirmed on non-circular synthetic silhouettes (`Tier 2`) and supported by real-world box/area proxies (`Tier 3`).**
   - Comparing identical `ViT-S/16 Web + DinoUNetInspired` checkpoints differing only in supervision (`16C.7` **Pseudo-Mask** vs. **Box-Mask**):
     - **Visible Boundary IoU (`2 px`, `0–60%` occ):** `0.0040` (`Box`) → **`0.1566` (`Pseudo`, `39×`; `Δ=+0.1526, p=0.000`)**.
     - **Visible Mask IoU:** `0.1576` → **`0.4220` (`Δ=+0.2644, p=0.000`)**; **BF1@2px:** `0.0397` → **`0.5051`**; **HD95:** `16.21 px` → **`6.39 px`**.
     - **Box-fill ratio (`rect = 1.0`, GT articulated human ≈ `0.55`):** `0.8166` (`Box`, inflated rectangles) vs. **`0.5815–0.6143`** across all `8` pseudo-mask models.
     - **Real IR `val600` (`a64`):** `Box` collapsed to `AP75=0.1059`, `area_ratio50=1.414` (`+41%` oversized), `FP50=0.5400`, `warm_glare_fp=201`, vs. `Pseudo` `AP75=0.7938`, `area_ratio50=0.946`, `FP50=0.3067` (`Δ=−0.2333, p=0.000`).
     - **Real AOS `MR-25` (`a64, pos30`):** `Pseudo` beat `Box` by **`+61.46 pp LOSO R25`** (`0.9844` vs `0.3698`, scene-clustered `p=0.000`).
2. **Supervision and distillation — not backbone family — dominate non-circular boundary fidelity.**
   - Both distilled Stage 11.6/11.7 models significantly improved synthetic `vis_BIoU` over their matched control `Arm 0` (`0.1621`): **`Arm 1 (Feat KD): 0.2033` (`Δ=+0.0412, p=0.000`, `HD95=4.45 px`)** and **`Arm 2 (Ctr KD): 0.1933` (`Δ=+0.0312, p=0.000`, `BF1=0.5393`)**.
   - Across non-distilled pseudo-mask backbones, `vis_BIoU` differences were statistically indistinguishable (`ViT-L SAT − ViT-S`: `+0.0064, p=0.481`; `ConvNeXt-T − ViT-S`: `−0.0083, p=0.240`; `DINOvTree-B − ViT-B`: `−0.0074, p=0.268`).
3. **Root cause discovered for Stage 11.6/11.7's in-domain IR `val600` recall drop: *over-segmentation / fragmentation*, NOT missed heat.**
   - Distillation **cut warm-glare FPs nearly in half** on IR `val600` (`Arm 0: 125 → Arm 1: 76 → Arm 2: 66`), **while dramatically multiplying GT body fragmentation** (`ViT-S Pseudo: 8`, `Arm 0: 11`, **`Arm 1: 17`**, **`Arm 2: 26`** fragmented GTs; `loc_error_iou10_50`: `30 → 39 → 53 → 61`; `duplicate_fragment`: `3 → 3 → 2 → 9`). `DINOvTree-B` achieved the cleanest real IR FP profile (**`5` fragmented GTs, `63` warm glare FPs, `13` cool canopy FPs, `FP50=0.1833`, `F1_50=0.8889`**).
4. **Occlusion failure modes cleanly separate into geometric blind spots vs. thermal-contrast collapse (`Tier 2`).**
   - **`84%–95%`** of all multi-view misses sit inside **oracle physical blind spots** (`36/42` for `ViT-S Pseudo/ConvNeXt/DINOvTree/Arm 0/Arm 1`, `37/42` `ViT-L SAT`, `37/44` `Arm 2`).
   - On `0%`-occlusion scenes, **low person contrast (`0.56`) stays easy (`R25=0.917–1.000`)**, whereas **hot `310 K` near-isothermal summer ground destroys every thermal model (`single R25 = 0.000` for all 8 pseudo-mask models; `mv R25 = 0.000–0.417` [`ViT-L SAT` best])**.
   - **Critical caveat on `ViT-S Box-Mask` synthetic occlusion curve:** Its seemingly higher raw `mv_hit25` at `60–95%` occ (`0.460` in `100%_blind` cells!) is an **artifact of bloated false-positive canopy blobs** (clearly visible in `07_synthetic_silhouette_contour_gallery.png`), **not** through-foliage perception.
5. **Empty-forest clutter sources (`Tier 3B`, `F8/F10`):** **`~97%–100%`** of raw empty-forest components (`thr=0.30, a≥64`) in pseudo-mask models are **warm sunlit hotspots (`≥q90`)**, ranging from `6.7/6.8` (`Arm 2` / `DINOvTree-B`) to `10.9/11.0` (`ConvNeXt-T`), whereas `ViT-S Box-Mask` produces mostly **cool-canopy** blobs (`6.2/8.2`). Raising `min_area` from `48 → 64` slashed `LOSO FP25` for `ViT-S Pseudo` (`0.5333→0.3333`, `FROC25 0.8802→0.9948`), `ConvNeXt-T` (`0.5000→0.3667`), `ViT-L SAT` (`0.4667→0.3000`), and `Arm 0` (`0.5000→0.2667`), whereas distilled `Arm 1/2` already stayed `≤ 0.4000` even at `a48`.

---

## 2. Tier 1 — Local Independent Human Mask Audit

Source: [`tier1_real_mask_audit.csv`](stage_11_8/tier1_real_mask_audit.csv):

| Dataset | Domain | Annotations | Non-Empty Pixel Masks | Eligible for Human Boundary GT |
|---|---|---:|---:|---|
| `ForestPersonsIR val600` | `aerial_thermal_person` | `600` | `0` | **No** (boxes + visibility only) |
| `ForestPersons RGB val` | `aerial_rgb_person` | `37,395` | `0` | **No** (boxes + visibility only) |
| `AOS Zenodo 4024677` (`O1..O6, F8, F10`) | `aerial_thermal_rgb_aos` | `192` | `0` | **No** (reference-vp boxes only) |
| `ISIC 2016` | `medical_dermoscopy_non_person` | `0` | `0` | **No** (excluded non-person domain) |

Accordingly, **exact pixel-level boundary metrics are reported strictly under Tier 2 (synthetic articulated silhouettes)**, and all Tier 3 real-world metrics are labeled **proxy diagnostics**.

---

## 3. Tier 2 — Controlled Synthetic `MR-29` Boundary & Occlusion Analysis

Sources: [`synthetic_boundary_summary.csv`](stage_11_8/synthetic_boundary_summary.csv), [`synthetic_occ_curves.csv`](stage_11_8/synthetic_occ_curves.csv), [`synthetic_blocked_ray_bins.csv`](stage_11_8/synthetic_blocked_ray_bins.csv), [`synthetic_contrast_failure_sep.csv`](stage_11_8/synthetic_contrast_failure_sep.csv) (`36` scenes × `16` views = `576` frames, `108` articulated persons, `48` targets in `0–60%` occ).

| Model | `visBIoU (2px)` | `amodal BIoU` | `vis Mask IoU` | `vis Dice` | `vis BF1@2px` | `HD95 (px)` | `Box Fill` | `Compact.` | `MV Miss (Blind)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 1 (Feat KD)`** | **`0.2033`** | **`0.1912`** | **`0.4492`** | `0.5203` | `0.5367` | **`4.45`** | `0.6074` | `0.8768` | `42 (36)` |
| **`Arm 2 (Ctr KD)`** | `0.1933` | `0.1842` | `0.4447` | **`0.5213`** | **`0.5393`** | `5.16` | `0.5941` | `0.8455` | `44 (37)` |
| `ViT-B Web` | `0.1762` | `0.1734` | `0.4386` | `0.5106` | `0.5111` | `5.41` | `0.5815` | `0.8649` | `43 (37)` |
| `DINOvTree-B QT` | `0.1687` | `0.1633` | `0.4356` | `0.5113` | `0.5128` | `4.66` | `0.6143` | `0.8917` | `42 (36)` |
| `ViT-L SAT-493M` | `0.1630` | `0.1644` | `0.4116` | `0.4861` | `0.4901` | `7.45` | `0.6034` | `0.8147` | `42 (37)` |
| `Arm 0 (No KD)` | `0.1621` | `0.1594` | `0.4314` | `0.5098` | `0.5144` | `5.46` | `0.6102` | `0.8885` | `42 (36)` |
| `ViT-S Pseudo (16C.7)` | `0.1566` | `0.1524` | `0.4220` | `0.5011` | `0.5051` | `6.39` | `0.6094` | `0.8629` | `42 (36)` |
| `ConvNeXt-Tiny` | `0.1483` | `0.1477` | `0.4200` | `0.4964` | `0.4853` | `6.24` | `0.5915` | `0.8543` | `42 (36)` |
| `ViT-S Box-Mask` | `0.0040` | `0.0073` | `0.1576` | `0.2484` | `0.0397` | `16.21` | `0.8166` | `0.9166` | `21 (20)*` |

*`*` Inflated rectangular blobs in `ViT-S Box-Mask` fire inside `100%_blind` cells (`mv_hit25 = 0.4595`), creating an artifactual recall advantage in Fig 1/Fig 3 — confirmed visually in Fig 7.*

- **Exact blocked-ray bins (`ViT-S Pseudo` `single R25 / mv R25 / visBIoU`):** `0–20%`: `1.000 / 1.000 / 0.245`; `20–50%`: `0.800 / 1.000 / 0.258`; `50–80%`: `0.000 / 1.000 / 0.089`; `80–100%`: `0.000 / 0.571 / 0.021`; `100%_blind`: `0.000 / 0.027 / 0.000`.
- **Contrast stress (`0%` occ, `single R25 / mv R25`):** `warm_occ00`: `1.000 / 1.000` (all 9); `low_contrast_occ00`: `0.917–1.000 / 1.000` (all 9); **`hot310k_occ00`: `0.000 / 0.000` (`ViT-S Pseudo 0.083`, `ViT-L SAT 0.417` best)**.

---

## 4. Tier 3A — Real `ForestPersonsIR val600` Proxy Diagnostics (`a64, p90, thr=0.99`)

Sources: [`ir_val600_proxy_diagnostics.csv`](stage_11_8/ir_val600_proxy_diagnostics.csv), [`ir_val600_visibility_stratified.csv`](stage_11_8/ir_val600_visibility_stratified.csv) (`test1376` locked; **zero merged components** across all 9 models):

| Model | `AP` | `AP50` | `AP75` | `R50` | `FP50` | `F1_50` | `ctr_err` | `area_r` | `Frag GT` | `Loc Err` | `Dup Frag` | `Warm FP` | `Cool FP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ViT-S Pseudo` | `0.6673` | `0.9237` | `0.7938` | `0.9550` | `0.3067` | `0.8445` | `1.76 px` | `0.946` | `8` | `30` | `3` | `114` | `37` |
| `ViT-S Box` | `0.3317` | `0.9336` | `0.1059` | `0.9617` | `0.5400` | `0.7688` | `2.67 px` | `1.414` | `1` | `24` | `0` | `201` | `99` |
| **`ViT-L SAT`** | **`0.6827`** | `0.9321` | `0.8195` | **`0.9733`** | `0.2900` | `0.8601` | `1.67 px` | `0.949` | `11` | `24` | `3` | `115` | `32` |
| **`ConvNeXt-T`** | `0.6808` | `0.9134` | **`0.8265`** | `0.9400` | `0.2800` | `0.8468` | **`1.52 px`** | `0.948` | `8` | `41` | `1` | `109` | `17` |
| `ViT-B Web` | `0.6520` | `0.9122` | `0.7769` | `0.9467` | `0.1900` | `0.8861` | `1.59 px` | `0.932` | `6` | `30` | `2` | `68` | `14` |
| **`DINOvTree-B`** | `0.6680` | `0.9207` | `0.7860` | `0.9467` | **`0.1833`** | **`0.8889`** | `1.59 px` | `0.953` | **`5`** | `33` | `1` | **`63`** | **`13`** |
| `Arm 0 (NoKD)` | `0.6580` | `0.9071` | `0.7797` | `0.9467` | `0.3383` | `0.8286` | `1.77 px` | `0.952` | `11` | `39` | `3` | `125` | `36` |
| `Arm 1 (Feat)` | `0.5962` | `0.8718` | `0.7169` | `0.9233` | `0.2633` | `0.8445` | `1.59 px` | `0.906` | `17` | `53` | `2` | `76` | `27` |
| `Arm 2 (Ctr)` | `0.5547` | `0.8169` | `0.6523` | `0.9133` | `0.2650` | `0.8386` | `1.93 px` | `0.909` | `26` | `61` | `9` | `66` | `23` |

*Visibility highlight (`20%` heavily occluded):* `ViT-L SAT` achieved **`1.000`**; `ViT-S Pseudo` `0.972`; `Arm 0` `0.977`; `ConvNeXt-T` `0.967`; `Arm 1` `0.958`; `Arm 2` `0.948`.

---

## 5. Tier 3B — Real AOS `Zenodo 4024677` `min_area` Sensitivity & Empty-Forest Sources

Sources: [`aos_min_area_sensitivity.csv`](stage_11_8/aos_min_area_sensitivity.csv), [`aos_per_scene_empty_taxonomy.csv`](stage_11_8/aos_per_scene_empty_taxonomy.csv) (`pos30` denominator; `Arm 1/2` strict 6-fold OOF, others zero-shot; protected `TEST` locked):

| Model | `a48` `FROC25 / R25 / FP25 / emp` | `a64` `FROC25 / R25 / FP25 / emp` | `F8/F10` Warm / Cool Raw Comps |
|---|---|---|---|
| **`ViT-S Pseudo (16C.7)`** | `0.8802 / 0.9844 / 0.5333 / 0.0000` | **`0.9948 / 0.9844 / 0.3333 / 0.0000`** | `8.6 / 0.2` (`total 8.8`) |
| `ViT-S Box (16C.7)` | `0.3594 / 0.3698 / 0.6333 / 0.0000` | `0.3594 / 0.3698 / 0.6333 / 0.0000` | `2.0 / 6.2` (`total 8.2`) |
| `ViT-L SAT (11.2)` | `0.9271 / 0.9375 / 0.4667 / 0.0000` | `0.9531 / 0.9219 / 0.3000 / 0.0000` | `8.1 / 0.2` (`total 8.3`) |
| **`ConvNeXt-T (11.5)`** | `0.8750 / 0.9688 / 0.5000 / 0.0500` | **`0.9844 / 0.9688 / 0.3667 / 0.0833`** | `10.9 / 0.1` (`total 11.0`) |
| `ViT-B Web (11.4)` | `0.9635 / 0.9583 / 0.3000 / 0.0000` | `0.9531 / 0.9479 / 0.4333 / 0.1333` | `7.3 / 0.4` (`total 7.7`) |
| `DINOvTree-B (11.4)` | `0.9740 / 0.9740 / 0.4667 / 0.0667` | `0.9375 / 0.9479 / 0.5000 / 0.2167` | **`6.8 / 0.0`** (`total 6.8`) |
| **`Arm 0 (NoKD, 11.6)`** | `0.8906 / 0.9792 / 0.5000 / 0.0000` | **`0.9844 / 0.9792 / 0.2667 / 0.0000`** | `9.4 / 0.1` (`total 9.5`) |
| `Arm 1 (Feat, OOF)` | **`0.9844 / 0.9740 / 0.4000 / 0.0000`** | `0.9688 / 0.9583 / 0.3000 / 0.0167` | `7.2 / 0.0` (`total 7.2`) |
| `Arm 2 (Ctr, OOF)` | `0.9740 / 0.9427 / 0.3667 / 0.0333` | `0.9583 / 0.9219 / 0.3000 / 0.0833` | **`6.7 / 0.1`** (`total 6.8`) |

---

## 6. Key Paired Bootstrap Contrasts (`B = 2,000`)

Source: [`paired_bootstrap_ci.csv`](stage_11_8/paired_bootstrap_ci.csv):

| Contrast | Dataset | Metric | Δ (B − A) | 95% CI | `p` (2-sided) |
|---|---|---|---:|---|---:|
| **`Pseudo − Box (16C.7)`** | `Syn_MR29_occ0_60` | `vis_BIoU` | **`+0.1526`** | `[+0.1166, +0.1885]` | **`0.000`** |
| **`Pseudo − Box (16C.7)`** | `Syn_MR29_occ0_60` | `vis_MaskIoU` | **`+0.2644`** | `[+0.2011, +0.3239]` | **`0.000`** |
| **`Pseudo − Box (16C.7)`** | `IR_val600_a64` | `FP50_img` | **`−0.2333`** | `[−0.3050, −0.1650]` | **`0.000`** |
| **`Pseudo − Box (16C.7)`** | `AOS_MR25_a64 (scene_6)` | `R25` | **`+0.6146`** | `[+0.3708, +0.8001]` | **`0.000`** |
| `ViT-L SAT − ViT-S` | `Syn_MR29_occ0_60` | `vis_BIoU` | `+0.0064` | `[−0.0130, +0.0222]` | `0.481` |
| `ViT-L SAT − ViT-S` | `IR_val600_a64` | `R50` | **`+0.0183`** | `[+0.0033, +0.0333]` | **`0.020`** |
| `ConvNeXt − ViT-S` | `Syn_MR29_occ0_60` | `vis_BIoU` | `−0.0083` | `[−0.0251, +0.0043]` | `0.240` |
| `DINOvTree − ViT-B Web` | `Syn_MR29_occ0_60` | `vis_BIoU` | `−0.0074` | `[−0.0197, +0.0070]` | `0.268` |
| **`Arm 1 − Arm 0`** | `Syn_MR29_occ0_60` | `vis_BIoU` | **`+0.0412`** | `[+0.0243, +0.0606]` | **`0.000`** |
| **`Arm 2 − Arm 0`** | `Syn_MR29_occ0_60` | `vis_BIoU` | **`+0.0312`** | `[+0.0199, +0.0426]` | **`0.000`** |
| `Arm 2 − Arm 1` | `Syn_MR29_occ0_60` | `vis_BIoU` | `−0.0100` | `[−0.0282, +0.0079]` | `0.279` |

---

## 7. Deliverables, Preserved Integrity & Honest Limitations

- **Code & Config:** `src/forestpersons/segmentation/boundary_occlusion.py`, `scripts/run_stage11_8_boundary_occlusion.py`, `configs/publication/stage_11_8_boundary_occlusion.json`, `tests/test_stage11_8_boundary_occlusion.py`.
- **Exports (`docs/publication/stage_11_8/`):** `11` Unix-LF CSVs + [`stage_11_8_summary.json`](stage_11_8/stage_11_8_summary.json).
- **Local Figures (all 8 visually verified outside Git):** `01_synthetic_occlusion_curves_9models.png` through `08_real_aos_ir_proxy_failure_gallery.png`.
- **Preserved Workbooks (all 7 byte-identical):** `116-sheet: 0d78e120...`, `11.2: 8d1543c8...`, `11.3: e1de0e68...`, `11.4: a23421c9...`, `11.5: 2bc6cadc...`, `11.6: e161d9c8...`, `11.7: 8616a8e1...`.
- **New Cumulative Workbook (`71` sheets):** `LogXY_Publication_Benchmark_Stage11_8.xlsx` (`SHA-256: f76dd23a59b450b028841852795aefe1aa682945f4d0df2d4e8ceeca6b7a5f8a`).
- **Key Limitations:** Real `ForestPersonsIR` and `Zenodo 4024677` still lack pixel-level human silhouettes, so real-world boundary quality relies on proxy box/component diagnostics (`Tier 3`). Synthetic `MR-29` validates geometric silhouette sharpness cleanly (`Tier 2`) but simplifies canopy texture/radiometry compared with real LWIR UAV flights.

---

## 8. Recommendation for Next Step (Stage 11.9)

**Stopped awaiting explicit approval.** Proceed to **Stage 11.9 — Independent Validation and Statistical Ablation**, prioritizing: (1) multi-seed variance quantification for the top candidates (`ViT-S Pseudo`, `ViT-L SAT`, `ConvNeXt-Tiny`, `Arm 0/1/2` — especially resolving Stage 11.7's `Arm 0` vs `16C.7` single-seed gap), (2) nested scene-disjoint calibration across fixed `a64/p90` vs. `cal100` HPO, and (3) cross-dataset transfer checks (`POP`, `AIResQ`) prior to pre-declaring any authorized final endpoint.
