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
  disabled):** Strongest verified thermal localization and FP control on locked
  `ForestPersonsIR test1376`: `AP 0.5067`, `AP50 0.9617`, `AP75 0.5349`,
  `Recall 0.9690`, `FP/image 0.1977`; and strongest zero-shot precision/FP
  control on independent `AIResQ` (1,988 images, `Recall 0.4536`,
  `FP/image 0.3883`, `AP 0.2738` — though recall is lower than DINOv3 LoRA on
  `test1376` and below operational targets on `AIResQ`).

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
| `dino_unet_box_mask` | 1.000 | 0.4610 | 0.9633 | 0.3449 | 0.5365 | 0.4917 | 0.9467 | 1.0267 | ~24 ms/img |
| `dino_unet_pseudo_mask` | 0.409 | **0.6809** | 0.9203 | **0.8119** | **0.7585** | **0.8667** | 0.9450 | **2.7700** | **24.0 ms/img** (~41.7 FPS) |

- **Current limitations (NOT deployment-ready):**
  - Calibration on single-sequence `cal100` (`056`) selected `mask_threshold=0.30,
    score_threshold=0.60`, which fragmented detections on `val600` (`2.77`
    FP/image, far above the `0.425` budget).
  - Locked `ForestPersonsIR test1376` has **not** been evaluated yet.
  - RGB `DinoUNetInspired` full-dataset training is prepared in
    `scripts/train_dino_unet.py` and unexecuted.
  - Treat `DinoUNetInspired` as a **high-priority experimental localization
    architecture** requiring multi-sequence calibration/post-processing and
    full-dataset validation, not a deployment-ready detector.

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
| **Best thermal recall (validated reference)** | `Thermal LoRA Full-MVR` (`thermal_lora_full_mvr_train3000`, thr `0.58`) | Validated reference | `ForestPersonsIR test1376`: `Recall 0.9901`, `FP 0.2733` (`val600`: `Recall 0.9850`) | Provenance is `train3000`; degrades sharply zero-shot on `AIResQ` |
| **Best thermal FP control (validated reference)** | `Thermal YOLO11s` (`thermal_yolo11s_train1000`, thr `0.02`) | Validated reference | `ForestPersonsIR test1376`: `FP 0.1977` (`Recall 0.9690`, `AP 0.5067`); `AIResQ 1988`: `FP 0.3883` (`AP 0.2738`) | Lower recall than DINOv3 LoRA on `test1376` (`0.9690` vs `0.9901`) |
| **Best thermal localization (`AP` / `AP75` / FROC IoU75)** | `DinoUNetInspired` pseudo-mask (`thermal_dino_unet_pseudo_mask`) | **Experimental pilot** | `ForestPersonsIR val600`: `AP 0.6809`, `AP75 0.8119`, `FROC IoU75@0.425 0.8667` | **Not deployment-ready:** cal-transferred `FP 2.77/img` on `val600`; `test1376` untouched |
| **Best high-altitude tiny-person thermal coverage** | `Thermal Mixed 1:1 Replay` (`thermal_mixed_replay_1to1`) + `full+2x2` SAHI | Validated adaptation + pilot tiling | `POP dev200`: tiny (`<32px`) IoU50 cov `96.8%`, `AP75 0.1990` (+34.7%), `FP 0.455` | 5.1× inference latency (`1.28s/img` on M4 MPS); `test900` untouched in SAHI pilot |
| **Best measured inference speed** | `DinoUNetInspired` (`256×320`) / `YOLO11s` (`640×640`) | Measured on M4 MPS | `DinoUNetInspired`: `24.0 ms/img` (~41.7 FPS); `YOLO11s` RGB/IR: fast single-pass CNN; `Full-MVR` (`672`): ~`250 ms/img` | NVIDIA CUDA latency remains unmeasured until verified on cluster GPU |
| **Best reference architecture for further DINOv3 research** | Frozen/LoRA `Full-MVR FCOS` (baseline reference) + `DinoUNetInspired` (localization research) + `block9` ablation | Reference + active research | Canonical baseline (`holdout1200`, `test1376`, `AIResQ`) plus high-IoU U-Net pseudo-mask pathway | Keep retired FCOS loss/head variants closed; prioritize full-dataset CUDA runs and calibration |
