# AOS Research Extension Plan (Oliver Bimber Portfolio Integration — December 10, 2026)

**Date:** 2026-12-10  
**Parent Canonical Roadmap:** [`docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`](MASTER_RESEARCH_ROADMAP_2026-12-10.md) (`MR-00`–`MR-22`)  
**Audited Literature Base:** [`docs/research/bimber_publication_screening.csv`](../research/bimber_publication_screening.csv) (205 unique records), [`docs/research/bimber_relevant_publications.md`](../research/bimber_relevant_publications.md), and [`docs/research/bimber_literature_to_experiment_matrix.csv`](../research/bimber_literature_to_experiment_matrix.csv) (29 actionable AOS papers).  
**Execution Status:** Prepared research extension — zero new training, inference, or large dataset downloads executed in this milestone.

---

## 1. Newly Partially-Resolved vs. Remaining AOS Blockers

Inspecting `JKU-ICG/AOS` (`stable_release`), `Zenodo 4024677/README_v2.md`, and `Zenodo 6382373/README_v2.md` updated our October 31 geometry audit:

- **Newly Partially Resolved:**
  1. **Labeled single-view thermal split (`Zenodo 4024677/YOLO.zip`, `7.96 GB`, CC BY 4.0 + MIT code):** Contains `./data/SARAOS/img/` (labeled single thermal frames) alongside `./data/SARAOS/AOS/` (labeled integral thermal frames), trained Darknet YOLOv3-SPP weights, precomputed test JSON predictions (`SARAOS-AOS-*_test.json`, `SARAOS-img-*_test.json`), and MIT `evaluate.m`.
  2. **Flight `F0` DEM + AOS renderer (`JKU-ICG/AOS`):** `AOS for Own Projects/LFR/data/F0/{DEM, images_ldr, poses}` and `LFR_SIMPLE/{pyaos.pyx, LFR_utils.py, setup_Unix.py}` provide a real DEM mesh and Cython/Python light-field renderer for Flight `F0` (note: `LFR_SIMPLE` code has a non-commercial license; `F0` data is CC BY 4.0).
  3. **Focal-plane metadata in `Zenodo 6382373` filenames (already local):** Filenames encode `SiteName_rotationangle_focalPlaneHeight_focalPlaneXTilt_focalPlaneYTilt_ContrastaadjustmentwithAHE.png`, enabling zero-download focal-plane sensitivity analysis on already-downloaded integral images.
- **Remaining Blockers (Consolidated Request for Prof. Oliver Bimber / JKU-ICG):**
  1. DEM/OBJ/PLY terrain surfaces + COLMAP-frame transforms for the remaining **17 of 18** flights in `4024677`.
  2. Exact virtual-camera intrinsics/extrinsics and focal-plane rendering configs mapping `RAW_lowresRGB.zip` (`4024677`) to `Integral Images.zip` (`6382373`).
  3. Original 3D person contours or raw-RGB frame annotations (and person track IDs) for `RAW_lowresRGB` / `RAW_highresRGB`.
  4. Exact source-frame ordering/selection and integral intensity normalization settings used to generate `6382373`.
  5. Public code/weight/license status for 2026 preprints `arXiv:2606.19985` (Vision-Reasoning Occlusion Removal), `arXiv:2610.09417` (`trACT`), and `arXiv:2611.04548` (Void Points).

---

## 2. Detailed Experiment Specifications (`MR-17` through `MR-22`)

All future actual runs must satisfy mandatory online W&B tracking (`--wandb-mode online`, aggregate tables/charts only), calibration-only threshold selection (`<= 0.425` FP/image reference budget), and strict separation of raw-view, integral-view, synthetic, and moving-target evaluation protocols.

### `MR-17` — Single + Integral Multispectral Fusion Detection Benchmark (Priority 4 — Highest New Research Value)
- **Paper & Code:** `BIM-004` — Youssef & Bimber (2024), *Remote Sensing* 16(4):673 (`10.3390/rs16040673`); `Zenodo 10450971` (`Code.zip`, `18.84 MB`, MIT code) & `Zenodo 10210035` (`Data.zip`, `7.87 MB`, sample only).
- **Hypothesis:** Single-view frames retain crisp person silhouettes (supporting high-IoU `AP75`), whereas AOS integral frames suppress foliage occluders (supporting recall under heavy canopy). Fusing them in a verified common coordinate frame may improve downstream `AP75` and recall over either single-view or integral-view alone.
- **Non-repetition:** Phase 9 tested only naive mean/weighted fusion of *RGB integral + thermal integral* (both blurry); it never fused sharp *single-view + integral* frames or evaluated Youssef & Bimber's salience fusion network on detection metrics (`AP`/`AP75`/`FP/img`).
- **Dataset, Annotations & Geometry:**
  - Stage 1 (Thermal single vs. integral): Verified common-scene splits from `Zenodo 4024677/YOLO.zip` (`SARAOS/img` + `SARAOS/AOS`) and Flight `F0` DEM-aligned single+integral pairs.
  - Stage 2 (Multispectral transfer): Alignment-verified `WiSARD` RGB+thermal pairs (gated on `src/forestpersons/rgb_thermal_feasibility.py`).
  - *Never* transfer annotations across unregistered frames.
- **Models & Baselines:** Compare Single RGB, Single Thermal, Integral RGB, Integral Thermal, Single+Integral Fusion (MIT `Code.zip` preprocessing + late/channel fusion baselines), and Multispectral RGB–Thermal Fusion using Frozen/LoRA Full-MVR FCOS, `DinoUNetInspired` (box & thermal pseudo-mask), and `YOLO11s`.
- **Calibration, Eval & Stop Conditions:** Calibration-only thresholds (`<=0.425` FP/img); measure `AP`, `AP50`, `AP75`, `AR@100`, `Recall`, `FP/img`, `FROC`, latency, memory. **Stop** if spatial alignment check fails, or if fused detection fails to beat the strongest single input on validation splits (preserve negative result; never infer detection gains from MI/VIF/PSNR alone).
- **Estimated Resources:** `18.84 MB` `Code.zip` + `7.96 GB` `YOLO.zip` (approval-gated); 1–4 GPU hours on single CUDA GPU.

### `MR-18` — AOS Optical/Geometric Image-Formation Hyperparameter Optimization (Priority 2/4)
- **Papers:** `BIM-013` (*Fast Automatic Visibility Optimization*, `10.1109/lgrs.2020.2987471`), `BIM-014` (*Pose Error Reduction*, `10.1109/lgrs.2021.3051718`), `BIM-021` (*Statistical View*, `10.1109/jsen.2019.2922731`).
- **Hypothesis:** Optimizing optical/geometric AOS parameters (*focal-plane height, X/Y tilt, aperture size, view count `N`, pose focus, AHE normalization*) before detection using occlusion-invariant target variance or calibration-only Grid/Optuna search improves downstream `AP75` and recall independently of detector post-processing.
- **Non-repetition:** Distinct from detector post-processing HPO (`MR-02` Phase 16C.7) and model fine-tuning HPO (`MR-11`). Uses **deterministic Grid Search / native Optuna** (preserving the MALA feasibility audit — no DFT-coupled MALA wrapper).
- **Controlled Execution Stages:**
  - **Stage 18A (Zero download, local):** Parse `focalPlaneHeight`, `XTilt`, `YTilt`, `rotation`, and `AHE` directly from already-local `Zenodo 6382373` filenames on TRAIN/VALID scenes only (`TEST` locked) to measure downstream detector sensitivity.
  - **Stage 18B (Flight `F0` DEM + `LFR_SIMPLE`):** Optimize synthetic aperture width, view count `N`, and focal-plane height/tilt via Grid/Optuna on `F0` (subject to non-commercial license check & Linux Cython/OpenGL build).
- **Stop Conditions:** Never tune on protected `TEST` scenes (`F0` must not be both tuned and claimed as an unseen test scene); halt if `LFR_SIMPLE` build or license blocks execution.

### `MR-19` — Vision-Reasoning-Guided Occlusion Removal Safety Pilot (Priority 4 — Strictly Gated)
- **Paper:** `BIM-002` — Youssef & Bimber (2026), *Vision-Reasoning-Guided Occlusion Removal from Light Fields* (`arXiv:2606.19985`).
- **Hypothesis:** LFI geometric occlusion suppression followed by multi-sample VLM semantic restoration may recover partially obscured person shapes for DINOv3/YOLO detection, but carries a serious risk of **generative person hallucinations** in empty forest scenes.
- **Gates & Evaluation:** Blocked until public code, model weights, and license are verified. Once available, evaluate on both **person-present** and **verified empty-forest negative controls**, explicitly separating: (a) recovered true positives & `ΔAP75`, vs. (b) **hallucinated false positives** induced by unsupported VLM generation. Any unsupported generative person artifact is logged as a critical safety failure.
- **Estimated Resources:** ≥24 GB CUDA GPU; VLM inference + multi-sample fusion latency profiling.

### `MR-20` — Motion-Aware Temporal Detection & Tracking (`trACT` / `IAOS` / `Through-Foliage Tracking`, Priority 5)
- **Papers:** `BIM-003` (`trACT`, `arXiv:2610.09417`), `BIM-007` (`IAOS`, `10.3390/drones6090231`, Zenodo `6966437`, `79.2 MB`), `BIM-008` (*Through-Foliage Tracking*, `10.34133/2022/9812765`, Zenodo `5680949`, `361 MB`).
- **Hypothesis:** Explicit physical motion-revelation (TMP / Radon-filtered IAOS / calibrated 10-camera temporal integration) recovers **moving** occluded people far more reliably than retired action-free latent feature forecasting (`Phase 16B DINO-WM`).
- **Protocol Guardrail:** Requires verified timestamps, camera stabilization/correspondence, and moving-person labels. Evaluate **strictly separately** from stationary-person detection — **never** claim motion-dependent detectors cover stationary or unconscious missing persons.
- **Estimated Resources:** `79.2 MB` (`IAOS`) / `361 MB` (`Through-Foliage Tracking`) after approval; local M4 or single GPU.

### `MR-21` — AOS-Domain Anomaly Detection & Weitefeld Strip Separation (Priority 5)
- **Papers:** `BIM-001` (*Nature Scientific Data* 2026, `10.1038/s41597-026-07101-w`, Weitefeld Zenodo `15848419`), `BIM-005` (*Synthetic Aperture Anomaly Imaging*, `10.3390/rs15184369`, Zenodo `7867080`, `123 MB`), `BIM-020`.
- **Non-repetition:** Do **not** repeat failed single-frame RGB RX/Patch-kNN/EfficientAD baselines. Evaluate only synthetic-aperture-domain anomaly cues (`Zenodo 7867080`) or Weitefeld strip-level anomaly-vs-person separation while explicitly enforcing `anomaly != confirmed person` (no fabricated person labels).

### `MR-22` — Controlled AOS Simulation & 3D Occlusion/Void Uncertainty (Priority 5)
- **Papers:** `BIM-015` (FoV & MIT `aos-simulation` / Magdeburg Gazebo `33,000` scenes), `BIM-016` (*Reciprocal Visibility*), `BIM-017` (*Predicting Void Points*, `arXiv:2611.04548`), `BIM-018` (`DeepForest`).
- **Objective:** Use controlled synthetic forest occlusion (`100` vs. `200` trees/ha, known ground-truth person poses/boxes, controlled FoV & view count `N`) to test synthetic-to-real fine-tuning and occlusion/void uncertainty maps (identifying poorly observed canopy patches rather than falsely marking them person-free).
- **Guardrail:** Keep full 3D forest biomass reconstruction, event cameras (`BIM-023`), drone swarms (`BIM-026`/`027`), and robot-dog peering (`BIM-024`) strictly conditional outside immediate 2D SAR deployment, and **never** equate synthetic detection AP to real UAV performance.
