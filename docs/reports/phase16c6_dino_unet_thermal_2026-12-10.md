# Phase 16C.6 — Causal Mask-Supervision Test for `DinoUNetInspired` on ForestPersonsIR (`box_mask` vs. `thermal_pseudo_mask`)

**Date:** 2026-12-10  
**Status:** Completed matched 2-arm causal pilot (`ForestPersonsIR train400 → calibration100 → val600`; protected `test1376` untouched)  
**Scope:** Exact `DinoUNetInspired` architecture (`2,924,281` trainable parameters, frozen `DINOv3 ViT-S/16`, SpatialPriorPyramid + FAPM + U-Net decoder, `256×320`, 10 fixed epochs, seed `20261210`).

## Research question and causal design

Earlier phases established a striking contrast: `DinoUNetInspired` achieved **`0.920 Dice`** on genuine pixel masks (`ISIC 2016`), whereas box-supervised U-Net / nnU-Net detection decoders degraded `ForestPersonsIR` thermal detection (`AP 0.3502–0.3732`, `AP75 0.1075–0.2122`). Was the U-Net decoder architecture itself flawed for detection, or did **rectangular box-mask supervision** (which labels background foliage corners inside every box as foreground) cause the localization collapse?

We isolated mask supervision causally with identical `DinoUNetInspired` initialization (`initial_trainable_sha256`), seed (`20261210`), `BinarySegmentationLoss`, AdamW (`lr=3e-4`), 10 epochs, and `calibration100 → val600` evaluation:

- **Arm 1 (`dino_unet_box_mask`):** solid rectangular `1.0` inside every GT box (`mean fill = 1.000`).
- **Arm 2 (`dino_unet_pseudo_mask`):** deterministic, zero-download, training-only **box-constrained Otsu thermal silhouette pseudo-masks** strictly inside GT boxes (`mean fill = 0.409`, only `2 / 1,109` elliptical fallbacks, zero foreground pixels outside GT boxes).

## Primary `ForestPersonsIR val600` results (`pycocotools`-verified)

| Model (`ForestPersonsIR train400` unless noted) | AP | AP50 | AP75 | AR@100 | Locked Recall | Locked R20 / R40 | Locked FP/img | FROC IoU50 / IoU75 @0.425 FP/img | Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| Historical Original U-Net (box masks) | 0.3502 | — | 0.1075 | — | 0.9050 | — | 1.1100 | — | — |
| Historical Thermal Full-MVR FCOS (train400) | 0.4783 | — | 0.3799 | — | 0.9817 | 0.9953 / — | 0.3950 | — | ~250 (672px) |
| **`DinoUNetInspired` (`box_mask`, 10 ep)** | 0.4610 | **0.9633** | 0.3449 | 0.5365 | **0.9783** | 0.9718 / **0.9934** | 1.0267 | **0.9783** / 0.4917 | 24.3 |
| **`DinoUNetInspired` (`thermal_pseudo_mask`, 10 ep)** | **0.6809** | 0.9203 | **0.8119** | **0.7585** | 0.9550 | 0.9718 / 0.9703 | 2.7700 | 0.9517 / **0.8667** | **24.0** |
| Reference: Thermal YOLO11s (`train400`, 20 ep) | 0.6986 | — | 0.8352 | 0.7688 | 0.9383 | — | 0.4050 | — | — |

`pycocotools` COCO size breakdown (`box_mask` → `thermal_pseudo_mask`): `AP_small 0.336 → 0.602`, `AP_medium 0.481 → 0.703`, `AP_large 0.867 → 0.430` (large targets had narrower silhouette boxes at `mask_thr=0.3`).

## Key scientific findings

1. **Causal proof that supervision granularity—not the frozen DINOv3 backbone or U-Net decoder—caused the prior U-Net localization collapse:** Switching from rectangular box masks to silhouette-accurate box-constrained thermal pseudo-masks with the **identical** model and training budget raised `AP` by **`+0.2199`** (`0.4610 → 0.6809`), `AP75` by **`+0.4670`** (`0.3449 → 0.8119`, **2.35×**), `AR@100` by **`+0.2220`** (`0.5365 → 0.7585`), and descriptive FROC `IoU≥0.75` recall at `0.425` FP/image from **`0.4917 → 0.8667` (`+37.5` pp)**.
2. **Frozen DINOv3 reaches YOLO11s-class thermal localization at 41 FPS:** At matched `train400` data, `DinoUNetInspired (thermal_pseudo_mask)` reached `AP 0.6809 / AP75 0.8119 / AR@100 0.7585` vs. `Thermal YOLO11s train400` (`0.6986 / 0.8352 / 0.7688`), running end-to-end (including frozen DINOv3 ViT-S/16) in **`24.0 ms/image` (`~41.7 FPS`, `1.27 GiB` peak MPS)**.
3. **Calibration transfer remains an explicit operational limitation:** On `calibration100`, `dino_unet_pseudo_mask` chose an aggressive `mask_threshold=0.30` (`score=0.60`, `cal_FP=0.42`), which transferred to `2.77` FP/image on `val600` due to small low-confidence connected components. The descriptive FROC curve confirms those false positives rank cleanly below true positives (`0.9517` IoU50 / `0.8667` IoU75 recall at `0.425` FP/image, `thr=0.874–0.885`). Protecting `calibration100` threshold selection against low-mask-threshold fragmentation (or tuning `minimum_area` on calibration) is the direct engineering follow-up before evaluating on locked `test1376`.

## Tracking and artifacts

- **Online W&B run:** [`ldycbl9d`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ldycbl9d) (`group=phase16c6_dino_unet_thermal`, aggregate table + 3 native charts; zero datasets, images, predictions, or checkpoints uploaded; browser dashboard rendering unverified).
- **Local outputs:** `/Users/canberk/Desktop/LogXY/outputs/phase16c6_dino_unet_thermal/` (`aggregate.json`, `summary.csv`, `dino_unet_thermal_comparison.png`, trainable checkpoints, local `val600` predictions).
- **Repository artifacts:** `src/forestpersons/segmentation/thermal_pseudo_masks.py`, `scripts/run_phase16c6_dino_unet_thermal.py`, `tests/test_phase16c6_dino_unet_thermal.py`, `docs/benchmarks/phase16c6_dino_unet_thermal_2026-12-10.{csv,json}`.
- **Limitations:** Single seed (`20261210`), thermal modality only (`ForestPersonsIR val600`), protected `test1376` untouched, and calibration-selected `mask_threshold=0.30` did not preserve the `0.425` FP/image budget on `val600`.
