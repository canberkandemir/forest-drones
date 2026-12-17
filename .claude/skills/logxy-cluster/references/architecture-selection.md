# Architecture Selection & Model Selection Matrix

Use this guide to choose the right LogXY architecture for a given research
objective, modality, and operational budget. **Never** compare metrics across
incompatible datasets or protocols, and **never** claim a single universal
winner.

## 1. Canonical DINOv3 Full-MVR + FCOS Detector

- **Backbone:** `facebook/dinov3-vits16-pretrain-lvd1689m` (ViT-S/16, 384-dim
  patch tokens, stride 16).
- **Feature aggregation (`Full-MVR`):** Multi-layer intermediate readout over
  transformer blocks `(3, 6, 9, 12)` combining native, fine, and coarse spatial
  branches from **one single image**. *Full-MVR is intermediate-layer feature
  aggregation, not multi-view image fusion.*
- **Detection head:** Shared FCOS classification + centerness + LTRB regression
  head (`DINOv3MVRFCOSHead`), trained with focal classification loss +
  `2.0 * SmoothL1(log LTRB)` + positive-only BCE centerness.
- **Adaptation regimes:**
  - **Frozen backbone:** Backbone weights immutable; supports fast cached-feature
    training (`scripts/train_dinov3_mvr_fcos.py`) or online image training
    (`scripts/train_dinov3_lora_mvr_fcos.py --arm frozen`).
  - **Rank-4 q/v LoRA:** Rank-4 (`alpha=16`, `dropout=0.05`) adapters on
    attention query/value projections; changes backbone activations and
    **requires online image-based training** (`scripts/train_dinov3_lora_mvr_fcos.py --arm lora`).
- **Modalities:** RGB (`ForestPersons`) and 3-channel-replicated grayscale
  thermal (`ForestPersonsIR`, `POP`, `AIResQ`).
- **Key Phase 16C.1–16C.3 findings:**
  - On canonical RGB `holdout1200` (50 sequences, 1,200 images, 1,461 people;
    10,000 paired bootstrap resamples), DINOv3's primary unresolved limitation
    is **high-IoU localization (`AP75 0.2741 / 0.2657`)**, not candidate
    availability or confidence calibration. Statistical evidence for RGB LoRA
    over Frozen remains uncertain (`ΔAP = +0.0032`).
  - On `clean_train400` (Phase 16C.3, capacity-matched `923,622` params),
    standalone **block-9** (`AP 0.2061`, `AP75 0.0729`, `FP 0.3117`) beat both
    `blocks9_12` (`AP 0.1836`, `AP75 0.0589`) and `full_mvr` (`AP 0.1748`,
    `AP75 0.0558`), showing block-12 degrades stride-16 RGB box precision under
    tight budgets.
  - **Do not repeat retired FCOS localization tweaks:** GIoU/CIoU, DFL, generic
    NMS/FPN/box-refinement, TOOD, legacy stride-8 U-Net FCOS, and confidence
    re-ranking are already retired by verified experiments.

## 2. YOLO11s Reference Detector

- **Architecture:** Standard Ultralytics `YOLO11s` single-class `person`
  detector (`640×640`, isolated YOLO environment `requirements-yolo.txt`).
- **RGB `train5000` (`rgb_yolo11s_train5000`, threshold `0.04`):** Strongest
  verified RGB detector on `ForestPersons holdout1200`: `AP 0.5710`,
  `AP50 0.9027`, `AP75 0.6247`, `AR@100 0.6373`, `Recall 0.9062`,
  `R20 0.7859`, `R40 0.8818`, `FP/image 0.3367`. Retains localization lead at
  all tested FP budgets (Phase 16C.1).
- **Thermal `train1000` (`thermal_yolo11s_train1000`, threshold `0.02`, HSV
  disabled):** Strongest verified thermal ranked `AP`/`AP75` and `test1376`
  recall (`ForestPersonsIR val600`: `AP 0.7796`, `AP75 0.9435`, `Recall 0.9933`,
  `FP/image 0.4817`; historically exposed `test1376`: `AP 0.6172`,
  `AP75 0.7147`, `AR@100 0.6937`, `Recall 0.9594`, `FP/image 0.7253`, median
  latency `20.7–22.5 ms/img`). On independent `AIResQ` (1,988 images, median box
  `8.66×11.26 px`), all source-locked detectors suffered severe tiny-target
  transfer collapse: YOLO recalled `76/2,643` (`Recall 0.02876`, `AP 0.00722`,
  `FP 1.9125`) vs. Frozen `20/2,643` (`Recall 0.00757`, `AP 0.00715`, `FP 1.3607`)
  and LoRA `20/2,643` (`Recall 0.00757`, `AP 0.00267`, `FP 1.4874`).

## 3. DinoUNetInspired Architecture (Experimental Research Pilot)

Implemented in `src/forestpersons/segmentation/dino_unet.py` with thermal
pseudo-masks in `src/forestpersons/segmentation/thermal_pseudo_masks.py` and
full-dataset trainer in `scripts/train_dino_unet.py`.

- **Design:** Frozen `DINOv3 ViT-S/16` (blocks `3, 6, 9, 12`) +
  `SpatialPriorPyramid` (image-space strides `4, 8, 16, 32`) +
  `ConvolutionalAlignmentFusion` (portable replacement for CUDA-only deformable
  attention) + `FAPM` (Feature Adaptive Projection Module) + progressive U-Net
  decoder (`2,924,281` trainable parameters).
- **Supervision modes:**
  - `box_mask`: Rectangular union masks inside ground-truth boxes (supports both
    **RGB** and **thermal** detection).
  - `thermal_pseudo_mask`: Deterministic box-constrained 1D Otsu thermal
    silhouette pseudo-masks (`mode="thermal_pseudo_mask"`, thermal only; zero
    positive pixels ever outside GT boxes; elliptical fallback for degenerate
    patches; `mean_train_box_fill_ratio = 0.409` vs `1.000` for box masks).
- **Resolution & conversion:** Default `256×320` (must be divisible by 16);
  sigmoid probability maps converted via connected-component labeling
  (`mask_probabilities_to_detections`) using `mask_threshold` and `min_area=8`.
- **Calibration procedure:** Grid-search `(mask_threshold, score_threshold)`
  strictly on the disjoint `calibration` split to maximize recall under
  `FP/image <= 0.425`, then freeze both thresholds for `val` / `test`.
- **Verified Phase 16C.6 results (`ForestPersonsIR train400 → cal100 → val600`,
  `pycocotools`-verified, M4 MPS FP32):**

| Arm | Train Fill Ratio | AP | AP50 | AP75 | AR@100 | FROC IoU75@0.425 | Cal-Locked Recall | Cal-Locked FP/img | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dino_unet_box_mask` | 1.000 | 0.4610 | 0.9633 | 0.3449 | 0.5365 | 0.4917 | 0.9783 | 1.0267 | 24.3 ms/img |
| `dino_unet_pseudo_mask` | 0.409 | **0.6809** | 0.9203 | **0.8119** | **0.7585** | **0.8667** | 0.9550 | **2.7700** | **24.0 ms/img** (~41.7 FPS) |

- **Current calibration & selection status (Phase 16C.7 + MR-25/MR-28):**
  - Initial Phase 16C.6 uncalibrated settings (`mask_threshold=0.30, score_threshold=0.60`) fragmented detections on `val600` (`2.7700` FP/image).
  - **Phase 16C.7 calibration-only HPO** reduced `ForestPersonsIR val600` FP50 to **`0.3067`** (`R50 95.50%`, `AP50 0.9237`, `AP75 0.7938`). Locked `ForestPersonsIR test1376` remains **untouched** for this checkpoint.
  - **MR-25 & MR-28 Real AOS Leadership:** Under canonical 16-view geometric consensus (`geometry`: `mask_threshold=0.30`, `min_area=64`, percentile `0.90`, FP32 probability maps, `scale=0.65`), `thermal_dino_unet_pseudo_mask` achieved **`99.48%` FROC25@0.425**, **`97.50%` 6-fold LOSO R25**, **`0.3333` FP25/image**, and **`0.0000` empty-forest FP**, forming the primary thermal branch for Stage 9 `geometry`, `rescue`, and `weighted` pipelines.
  - **MR-23 Negative Finding:** Do **not** replace standalone `DinoUNetInspired` with single-stage joint `FCOS + segmentation` training (which suffered gradient interference and lower localization/FP efficiency).
  - RGB `DinoUNetInspired` full-dataset training (`scripts/train_dino_unet.py`) remains prepared but unexecuted.

## 4. High-Altitude Thermal Detection: SAHI 2×2 Tiled Inference

Implemented in `src/forestpersons/thermal_sahi.py`, `scripts/infer_logxy.py`
(`--sahi-tiles`), and `scripts/run_phase16c5_thermal_sahi.py`.

- **When to use:**
  - `none` (full-frame): Medium/large people (`>=32px`) at low-to-moderate
    altitude where latency (~0.25s/img on M4 MPS) is critical.
  - `2x2` (4 overlapping tiles, `overlap=0.20`): Small targets when full-frame
    large-object redundancy is unnecessary (~1.03s/img on M4 MPS).
  - `full+2x2` (full frame + 4 overlapping tiles merged by NMS): High-altitude
    mixed-scale thermal scenes containing tiny (`<32px`) people alongside
    medium/large targets (~1.28s/img on M4 MPS; 5.1× slower than full-frame).
- **Verified Phase 16C.5 results (`POP cal200 → dev200`, `protected_test900`
  untouched, zero training):**
  - **Strict zero-shot Frozen (`thermal_frozen_full_mvr_train1000`):**
    `full` → `full+2x2`: `AP 0.0498 → 0.1591` (3.19×), `AP75 0.0162 → 0.0967`
    (5.96×), IoU50 coverage `34.3% → 80.1%`, tiny (`<32px`) IoU50 coverage
    `0.0% → 35.5%`.
  - **Mixed 1:1 replay (`thermal_mixed_replay_1to1`):**
    `full` → `full+2x2`: `AP 0.2497 → 0.2791`, `AP75 0.1477 → 0.1990`
    (+34.7%), tiny IoU50 coverage `61.3% → 96.8%`, tiny IoU75 coverage
    `3.2% → 32.3%`, cal-locked FP/image `0.645 → 0.455`, latency
    `0.25s → 1.28s/img`.

## 5. Model Selection Matrix

Benchmarks are listed with their exact dataset and protocol; do not merge rows
across different benchmarks.

| Research / Operational Objective | Recommended Model / Checkpoint ID | Status | Benchmark & Verified Evidence | Key Caveat |
|---|---|---|---|---|
| **Best RGB detection (overall AP, AP75, Recall, FP)** | `YOLO11s` (`rgb_yolo11s_train5000`, thr `0.04`) | Validated reference | `ForestPersons holdout1200`: `AP 0.5710`, `AP75 0.6247`, `Recall 0.9062`, `FP 0.3367` | Image-disjoint selected split, not official full benchmark |
| **Best thermal recall (development `val600` / exposed `test1376`)** | `Thermal LoRA Full-MVR` (`val600`: `0.9983`) / `Thermal YOLO11s` (`test1376`: `0.9594`) | Validated references | `val600`: LoRA `0.9983` (FP `0.3650`), Frozen `0.9933` (FP `0.2250`), YOLO `0.9933` (FP `0.4817`); `test1376`: YOLO `0.9594` (FP `0.7253`), Frozen `0.8694` (FP `0.4397`), LoRA `0.8662` (FP `0.5756`) | None met `<=0.425` FP/img on `test1376`; severe collapse on tiny-target `AIResQ` |
| **Best thermal FP control (validated reference)** | `Thermal Frozen Full-MVR` (`thermal_frozen_full_mvr_train1000`, thr `0.61`) | Validated reference | `ForestPersonsIR val600`: `FP 0.2250` (`Recall 0.9933`); `test1376`: lowest `FP 0.4397` (`Recall 0.8694`); `AIResQ`: lowest `FP 1.3607` | Lower `AP`/`AP75` than `Thermal YOLO11s train1000` (`0.3678` vs `0.6172` on `test1376`) |
| **Best thermal localization (`AP` / `AP75`) & real AOS MV branch** | `Thermal YOLO11s` (`val600` ranked) / `DinoUNetInspired` pseudo-mask (Phase 16C.7 + MR-25/MR-28 AOS reference) | Validated vs. Selected AOS reference | `val600`: `Thermal YOLO11s` `AP 0.7796 / AP75 0.9435` (over budget `FP 0.482`); `DinoUNetInspired` pseudo-mask Phase 16C.7 `val600` `AP50 0.9237 / AP75 0.7938 / R50 95.50% / FP50 0.3067`; Real AOS `geometry` `FROC25 99.48% / LOSO R25 97.50% / FP25 0.333 / empty 0.000` | `test1376` untouched for `DinoUNetInspired`; weak raw-scene transfer requires separate site calibration |
| **Best high-altitude tiny-person thermal coverage** | `Thermal Mixed 1:1 Replay` (`thermal_mixed_replay_1to1`) + `full+2x2` SAHI | Validated adaptation + pilot tiling | `POP dev200`: tiny (`<32px`) IoU50 cov `96.8%`, `AP75 0.1990` (+34.7%), `FP 0.455` | 5.1× inference latency (`1.28s/img` on M4 MPS); `test900` untouched in SAHI pilot |
| **Best measured inference speed** | `YOLO11s` (`640×640`) / `DinoUNetInspired` (`256×320`) | Measured on M4 MPS | `Thermal YOLO11s`: `20.7–22.5 ms/img`; `DinoUNetInspired`: `24.0 ms/img` (~41.7 FPS); `Full-MVR` (`672`): `~255 ms/img` | NVIDIA CUDA latency remains unmeasured until verified on cluster GPU |
| **Best reference architecture for further DINOv3 research** | Frozen/LoRA `Full-MVR FCOS` (baseline reference) + `DinoUNetInspired` (localization research) + `block9` ablation | Reference + active research | Canonical baseline (`holdout1200`, `test1376`, `AIResQ`) plus high-IoU U-Net pseudo-mask pathway | Keep retired FCOS loss/head variants closed; prioritize Phase 16C.7 calibration, WiSARD, AOS, and full-dataset CUDA runs |

## 6. Complete Implemented Architecture Inventory (Maintained vs. Historical/Blocked)

| Category | Architecture / Workflow | Entry Point(s) | Status & Portability |
|---|---|---|---|
| **Maintained standalone** | RGB & Thermal Frozen/LoRA Full-MVR FCOS | `train_dinov3_mvr_fcos.py`, `train_dinov3_lora_mvr_fcos.py`, `infer_logxy.py --model mvr` | Portable CPU/MPS/CUDA; transferable checkpoints in `configs/checkpoints.json` |
| **Maintained standalone** | RGB & Thermal `YOLO11s` | `train_phase13_yolo11s.py`, `train_phase16a6_thermal_yolo.py`, `infer_logxy.py --model yolo11s` | Portable CPU/MPS/CUDA (isolated `requirements-yolo.txt` venv); transferable checkpoints |
| **Maintained standalone** | `DinoUNetInspired` (RGB box-mask & Thermal box/pseudo-mask) | `train_dino_unet.py`, `run_phase16c6_dino_unet_thermal.py`, `infer_logxy.py --model dino_unet` | Portable CPU/MPS/CUDA; Phase 16C.7 calibrated thermal checkpoints in `configs/checkpoints.json` (`val600` + real AOS `geometry` ref); RGB full-dataset prepared, unexecuted |
| **Maintained standalone** | Thermal SAHI `2x2` / `full+2x2` tiling & Mixed-replay adaptation | `infer_logxy.py --sahi-tiles`, `run_phase16c5_thermal_sahi.py`, `train_dinov3_lora_mvr_fcos.py` | Portable CPU/MPS/CUDA; `thermal_mixed_replay_1to1` checkpoint verified |
| **Historical / experiment-specific** | Legacy stride-8 U-Net & nnU-Net FCOS heads (`--arm unet/nnunet`) | `train_dinov3_mvr_fcos.py`, `infer_logxy.py --model mvr` | Completed (superseded by `DinoUNetInspired` pseudo-mask); retired for RGB FCOS |
| **Historical / experiment-specific** | `RT-DETR-L` (Ultralytics), TTA/WBF (`phase16a1/2`), Anomaly (`RX`, `EfficientAD`, patch-kNN), `ANN2SNN`, `AOS` integral RGB–thermal fusion, `Multi-view` pilot, `DINO-WM` action-free temporal | `train_phase14_rtdetr.py`, `run_phase16a1/2_*.py`, `run_efficientad_*.py`, `evaluate_dinov3_mvr_ann2snn*.py`, `run_aos_*.py`, `run_phase16b_dino_wm.py` | Completed historical pilots (mostly negative/bounded); `RT-DETR-L` 2-seed replication deferred behind P1–P5; `DINO-WM` closed without new track supervision |
| **Prepared / CUDA- or license-blocked** | `DEIMv2-L` (DINOv3 ViT-S), `DETR-R50` & `Deformable Faster R-CNN` (MMDetection), `D-FINE-S`, `RF-DETR-S` | `experiments/`, `train_deimv2_forestpersons.py`, `verify_mmdet_cuda_env.py` | Isolated / CUDA-only / license-gated; not validated merely by CUDA availability; deferred |

## 7. Stage 9 Selected Pipeline Routing & Retired Methods

- **Complete routing & profiles:** See [`configs/final_selection/`](../../../../configs/final_selection/), [`docs/showcase/model_zoo.md`](../../../../docs/showcase/model_zoo.md) (`30` profiles), and [`docs/benchmarks/final_selection_20261213/final_pipeline_routing.csv`](../../../../docs/benchmarks/final_selection_20261213/final_pipeline_routing.csv) (`20` operational conditions).
- **Do not repeat retired/rejected paths:**
  - `sequential` full-aperture AOS on moving `1.2 m/s` targets (`21` ghost FPs, `0–11.1%` FROC25).
  - `MR-23` single-stage joint `FCOS + segmentation` replacement of standalone `DinoUNetInspired`.
  - `MR-21` `SAAI` anomaly reranking/gating onto `MR-25` or RGB detectors (`0` gain / `97.2%` clothing false alarms).
  - Passive image-based blind-spot coverage estimators (`AUROC 0.0915–0.1360` in `MR-30` swarm study).
  - Automated RGB-only AOS inference (`Recall25 4.36%`).
  - Action-free `DINO-WM` temporal prediction.
  - Generic FCOS localization tweaks (GIoU/CIoU/DFL, generic NMS/FPN/box-refinement, TOOD, legacy stride-8 U-Net FCOS, confidence re-ranking).
