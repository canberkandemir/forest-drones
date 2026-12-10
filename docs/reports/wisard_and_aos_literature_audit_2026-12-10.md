# WiSARD Dataset & Oliver Bimber / AOS Literature & Feasibility Audit

**Date:** 2026-12-10  
**Trigger:** Supervisor Dr. Davide Baroli provided WiSARD (`https://sites.google.com/uw.edu/wisard/`), Zenodo AOS (`https://zenodo.org/records/4024677`), and Prof. Oliver Bimber's Google Scholar profile (`https://scholar.google.com/citations?hl=en&user=nmSh5i8AAAAJ&view_op=list_works&sortby=pubdate`).  
**Status:** Read-only documentation, repository, and local-artifact audit. Zero downloads, training, or evaluation executed in this audit.

---

## PART I — WiSARD DATASET AUDIT & RESEARCH PLAN

### 1. Verified Public Facts (Pre-Download Audit)

- **Official page:** `https://sites.google.com/uw.edu/wisard/`
- **Paper:** Daniel Broyles, Christopher R. Hayner, Karen Leung, *"WiSARD: A Labeled Visual and Thermal Image Dataset for Wilderness Search and Rescue"*, 2022 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), Kyoto, Japan, pp. 9467–9474, DOI `10.1109/IROS47612.2022.9981298`, arXiv [`2309.04453`](https://arxiv.org/abs/2309.04453).
- **Published scale (must be reverified on downloaded files before quoting as experiment denominators):**
  - `26,862` visual-only RGB images
  - `29,989` thermal-only (LWIR) images
  - `15,453` temporally synchronized visual–thermal pairs
  - Full `WiSARDv1` release: `~40.54 GB` (requires `~90–100 GB` free storage for archive + extraction + manifest staging)
  - Multimodal single-flight sample: `~971.6 MB` (**structural/format inspection ONLY** — one flight cannot support independent generalization or split-isolated benchmarking).
- **Annotation & structure characteristics (to verify upon Stage-1 sample inspection):**
  - Person bounding-box annotations (YOLO-style `.txt` / detection labels) across diverse wilderness environments, lighting, seasons, and weather.
  - **No verified visibility-level (`20/40/70/100`) labels** are guaranteed by public documentation — never fabricate visibility categories.
  - **CRITICAL ALIGNMENT CAVEAT:** The official page guarantees **temporal synchronization** for the 15,453 pairs, **NOT pixel-level spatial registration/alignment**. Do not assume shared pixel coordinates or apply feature-level RGB–thermal fusion before verifying camera intrinsics, extrinsics, and residual homography error on actual downloaded frames.
  - **License caveat (flagged in Phase 9):** Verify the exact license file included inside the release archive before commercial/company deployment; do not assume software-oriented display text covers all imagery terms without checking.

### 2. Phased Acquisition & Evaluation Plan (Approval-Gated)

1. **Stage W0 — Structural inspection (971.6 MB single-flight sample, optional local check after approval):** Verify directory layout, annotation schema, image resolutions, thermal bit-depth/polarity, flight/acquisition identifiers, and RGB–thermal spatial misalignment (median center shift, IoU, ORB/homography residual).
2. **Stage W1 — Full `WiSARDv1` (~40.54 GB) acquisition on external cluster (requires explicit approval):** Download to `$LOGXY_DATA_ROOT/wisard/`, verify archive checksums, audit missing/invalid boxes, exact/near duplicates, and flight/acquisition-group boundaries. Freeze flight-disjoint `train` / `calibration` / `val` / `protected_test` manifests.
3. **Stage W2 — Strict Zero-Shot Cross-Dataset Benchmark (no target tuning):**
   - **RGB references (source-locked thresholds):** `rgb_yolo11s_train5000` (`0.04`), `rgb_frozen_full_mvr` (`0.59`), `rgb_lora_full_mvr` (`0.59`).
   - **Thermal references (source-locked thresholds):** `thermal_yolo11s_train1000` (`0.02`), `thermal_frozen_full_mvr_train1000` (`0.61`), `thermal_lora_full_mvr_train3000` (`0.58`), plus `thermal_dino_unet_pseudo_mask` **only if** Phase 16C.7 yields a valid transferable calibration, and `full+2x2` SAHI if median target size `<32 px`.
   - Report `AP`, `AP50`, `AP75`, `AR@100`, `Recall`, `Precision`, `FP/image`, `FROC@0.425`, size-binned and environment-binned metrics, and latency.
4. **Stage W3 — Acquisition-Group-Disjoint Target Calibration & Inference HPO:** Optimize thresholds/SAHI parameters strictly on disjoint WiSARD calibration flights (`FP/image <= 0.425`) via Grid/Optuna (Workstream B); compare source-locked vs. target-calibrated on held-out flights.
5. **Stage W4 — Progressive Fine-Tuning & Source Retention:**
   - Frozen head → Rank-4 q/v LoRA → `DinoUNetInspired` (thermal pseudo-mask + RGB box-mask) → `YOLO11s` reference → mixed source-target replay.
   - Always measure source retention on `ForestPersons` / `ForestPersonsIR` to quantify catastrophic forgetting.
6. **Stage W5 — RGB–Thermal Fusion on 15,453 Synchronized Pairs (Alignment-Gated):**
   - **Gate:** Measure cross-modal spatial correspondence first (`src/forestpersons/rgb_thermal_feasibility.py`).
   - If misaligned without calibration, evaluate **late detection / confidence-weighted / modality-selective fusion** (or validated geometric registration) before any feature-level or cross-attention fusion. Always require beating the strongest single modality on matched pairs.

---

## PART II — OLIVER BIMBER & AIRBORNE OPTICAL SECTIONING (AOS) AUDIT

> **Update (Comprehensive Portfolio Screening Completed):** This initial audit has been extended to a 205-record deduplicated portfolio review across Semantic Scholar, Crossref, arXiv, ORCID, and `JKU-ICG/AOS` in [`docs/research/bimber_publication_screening.csv`](../research/bimber_publication_screening.csv), [`docs/research/bimber_relevant_publications.md`](../research/bimber_relevant_publications.md), [`docs/research/bimber_literature_to_experiment_matrix.csv`](../research/bimber_literature_to_experiment_matrix.csv), and [`docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md`](../planning/AOS_RESEARCH_EXTENSION_2026-12-10.md). Key verified updates: (1) `Zenodo 4024677/YOLO.zip` (`7.96 GB`, CC BY 4.0 + MIT code) contains labeled single-view thermal images (`SARAOS/img/`) alongside integral images (`SARAOS/AOS/`); (2) `JKU-ICG/AOS` hosts Flight `F0`'s DEM + `LFR_SIMPLE` renderer; (3) `Zenodo 6382373` filenames encode focal-plane height/tilt/rotation/AHE; and (4) Youssef & Bimber's MIT Single+Integral Fusion (`Zenodo 10450971`, `Code.zip`) can also be tested on alignment-verified WiSARD RGB–thermal pairs (`MR-17`), though WiSARD does not supply calibrated multi-view AOS flight geometry.

### 1. Verified Literature-to-Experiment Mapping (2020–2026)

Verified from Prof. Oliver Bimber's JKU profile (`https://research.jku.at/en/persons/oliver-bimber/`), official `JKU-ICG/AOS` repository (`https://github.com/JKU-ICG/AOS`), and published DOIs:

| Year | Verified Title & Authors | Venue / DOI | Modality & Geometry | Relevance to LogXY | Prior Local Work & Reproducibility Limit |
|---:|---|---|---|---|---|
| **2020** | *Search and Rescue with Airborne Optical Sectioning* — D. C. Schedl, I. Kurmi, O. Bimber | *Nature Machine Intelligence* (`10.1038/s42256-020-00261-3`) | Thermal + RGB multi-view → 512×512 integral image; requires camera poses + focal plane/DEM | Foundational SAR occlusion suppression; source of Zenodo `4024677` | Local Stage-1 `RAW_lowresRGB.zip` verified; raw-to-integral reprojection blocked by missing DEM/virtual-cam params |
| **2021** | *An Autonomous Drone for Search and Rescue in Forests using Airborne Optical Sectioning* — D. C. Schedl, I. Kurmi, O. Bimber | *Science Robotics* (`10.1126/scirobotics.abg1188`) | Autonomous thermal AOS scanning + onboard classification | Operational SAR pipeline & real-time constraints | Reference for Phase 18 deployment; hardware-specific |
| **2022** | *Combined Person Classification with Airborne Optical Sectioning* — I. Kurmi, D. C. Schedl, O. Bimber | *Scientific Reports* (`10.1038/s41598-022-07733-z`) | Multi-integral RGB + thermal classification; source of Zenodo `6382373` | Paired RGB + thermal integral benchmark (`9,612` pairs across 18 scenes) | **Already evaluated locally** (Phase 9 / AOS pilot): thermal AP `0.2628` beat mean fusion `0.1218` and α=0.90 `0.2492` on canonical 10-scene test |
| **2022** | *Through-Foliage Tracking with Airborne Optical Sectioning* — R. J. A. A. Nathan, I. Kurmi, D. C. Schedl, O. Bimber | *J. Remote Sensing* (`10.34133/2022/9812765`) | Sequential AOS integral frames + tracking | Directly relevant to temporal multi-view person tracking once valid tracks exist | Local AOS data lacks person IDs/tracks |
| **2022** | *Inverse Airborne Optical Sectioning* — R. J. A. A. Nathan, I. Kurmi, O. Bimber | *Drones* 6(9):231 (`10.3390/drones6090231`) | Camera pose / motion estimation correction | Useful if raw-view pose drift degrades multi-view alignment | Requires verified raw-view ground truth first |
| **2022** | *Evaluation of Color Anomaly Detection in Multispectral Images for Synthetic Aperture Sensing* — F. Seits, I. Kurmi, O. Bimber | *Eng* 3(4):541–553 (`10.3390/eng3040038`) | Multispectral color anomaly detection | Related to our retired RX/EfficientAD anomaly pilots | Prior RGB anomaly proposals underperformed supervised detectors |
| **2023** | *Synthetic Aperture Anomaly Imaging for Through-Foliage Target Detection* — R. J. A. A. Nathan, O. Bimber | *Remote Sensing* 15(18):4369 (`10.3390/rs15184369`) | Synthetic aperture anomaly imaging | Reference for vegetation-occlusion anomaly contrast | Lower priority than supervised DINOv3/Dino U-Net detection |
| **2023 / 2025** | *Drone swarm strategy...* (*Comm. Eng.* `10.1038/s44172-023-00104-0`) & *An autonomous drone swarm for detecting and tracking anomalies among dense vegetation* (*Nature Comm.* / `10.1038/s44172-025-00546-8`) — R. J. A. A. Nathan, I. Kurmi, O. Bimber et al. | *Communications Engineering* (2023) / *Nature* family (2025) | Multi-drone synchronized synthetic aperture | Relevant to future swarm/multi-view sensing; out of single-drone scope unless swarm data acquired | Code in `JKU-ICG/AOS` (*AOS for Drone Swarms*) |
| **2024** | *Fusion of Single and Integral Multispectral Aerial Images* — M. Youssef, O. Bimber | *Remote Sensing* 16(4):673 (`10.3390/rs16040673`) | Single-view + integral multispectral fusion | **High relevance:** tests combining sharp single-view detail with occlusion-suppressed integral views (addresses LogXY's localization vs. occlusion trade-off!) | Requires matched single-view + integral boxes in the same coordinate frame (currently blocked locally) |
| **2025** | *DeepForest: Sensing Into Self-Occluding Volumes of Vegetation With Aerial Imaging* — M. Youssef, J. Peng, O. Bimber | *Journal of Remote Sensing* (2025) | Drone synthetic aperture focal stacks + 3D CNN volumetric reconstruction | Conceptual reference for 3D volumetric under-canopy sensing (forestry/biomass focus, not person-box SAR) | Not a direct person-detection drop-in |
| **2025–2026** | *Through-Foliage Surface-Temperature Reconstruction for Early Wildfire Detection* (`arXiv:2511.12572`); *How Robot Dogs See the Unseeable: Peering* (*Science Robotics*, `10.1126/scirobotics.aed8577`, 2026) | *arXiv* (2025) / *Science Robotics* (2026) | Thermal reconstruction / quadruped lateral peering | Conceptual transfer of optical synthetic aperture to robotics/wildfire | Outside immediate UAV person-box benchmark |
| **2026** | *Vision-Reasoning-Guided Occlusion Removal* — M. Youssef, O. Bimber; and *trACT: temporal revelation Airborne Camera Trap* — O. Bimber, R. J. A. A. Nathan et al. (`arXiv:2610.09417`, Oct 2026) | Preprints / arXiv (2026) | LFI + VLM semantic occlusion removal; temporal revelation airborne camera trap | **High research interest:** semantic occlusion guidance & temporal motion revelation could pair with DINOv3 once code/weights/datasets are verified | Verify public code/license and benchmark compatibility before scheduling implementation |

### 2. Local AOS Inventory & Zenodo `4024677` / `6382373` Status

**Already downloaded and verified locally** under `/Users/canberk/Desktop/LogXY/data/aos/` (do **NOT** redownload):
- `downloads/RAW_lowresRGB.zip` (Zenodo `4024677`, `4,516,263,778` bytes, MD5 `f66ebeb35c324fa51bf8fed58a8f5f77`): 18 scenes, 6,271 raw 512×512 RGB frames, 6,271 thermal frames, 36 pose JSONs, COLMAP camera/image/point files, 18 KML flight tracks, RGB/FLIR calibration/rectification files.
- `downloads/Integral Images.zip` (Zenodo `6382373`, `5,034,548,706` bytes, MD5 `bbd996f24bb3fbdcff36e5b39a9add0a`): 9,612 RGB + 9,612 thermal 512×512 integral PNGs with paired YOLO person labels (7 train / 1 val / 10 test scenes).
- **Not downloaded yet:** `RAW_highresRGB.zip` and `YOLO.zip` (original AOS YOLO weights/configs on Zenodo `4024677`).
- **License boundary:** Zenodo datasets are **CC BY 4.0**, whereas the `JKU-ICG/AOS` source code repository carries a separate non-commercial research/evaluation license — verify license compatibility before incorporating repository code into company deliverables.

### 3. Official `JKU-ICG/AOS` Repository & Unresolved Geometric Multi-View Blockers

The official `JKU-ICG/AOS` repository provides 6 modules (*AOS Data*, *AOS Simulation*, *AOS for DJI*, *AOS Groundstation*, *AOS for Drone Swarms*, *AOS for Own Projects*) including light-field projection code using `poses.json` and terrain/focal-plane surfaces. However, our verified local Stage-1 audit (`docs/reports/aos_geometry_feasibility_recheck_2026-10-31.md`) confirmed that **raw-view person detection and raw-to-integral geometric multi-view evaluation remain BLOCKED** because the released Stage-1 Zenodo archives lack four exact artifacts:

1. **Scene terrain / DEM / OBJ / PLY surfaces** and their exact transform into the released COLMAP world frame.
2. **Exact virtual-camera pose and projection parameters** used to synthesize each released 512×512 integral image in Zenodo `6382373`.
3. **Original 3D person contours or raw-frame person bounding-box annotations** mapped to the exact raw RGB/thermal frame filenames (plus person IDs/tracks if available).
4. **Exact source-frame ordering/selection and focal-plane / integral normalization settings** linking raw frames in `4024677` to integral frames in `6382373`.

### 4. Exact Technical Request for Dr. Davide Baroli (to forward to Prof. Oliver Bimber / JKU-ICG if possible)

> **Optional Collaborator Request (AOS Geometry & Supervision):**
> To run a scientifically valid single-view vs. integral-image comparison and geometric multi-view DINOv3 evaluation on the released Zenodo `4024677` + `6382373` scenes (beyond integral-only evaluation), could JKU-ICG share or point us to:
> 1. The scene DEM / terrain mesh (`OBJ`/`PLY`) and its transform into the released COLMAP `[R|t]` frame for the 18 flights.
> 2. The exact virtual-camera pose/intrinsics and focal-plane height/tilt parameters used to render the `6382373` integral images.
> 3. Original 3D person contours or raw-frame person bounding boxes (and optional track IDs) for `RAW_lowresRGB` / `RAW_highresRGB`.
> 4. Confirmation of whether `YOLO.zip` (`4024677`) includes exact test-split evaluation scripts for a matched published-baseline comparison.

*(Do not assume collaboration or asset release is guaranteed; if unavailable, keep AOS scoped to verified integral-image comparisons and avoid invalid raw-to-integral box transfers.)*

### 5. Proposed AOS Experiments (Prerequisite-Gated)

- **Ready without new metadata (low compute):** Evaluate published AOS `YOLO.zip` weights (if downloaded and license-verified) on canonical 10-scene integral test vs. our existing DINOv3/YOLO integral baselines, keeping integral metrics strictly separate from raw-image benchmarks.
- **Gated on the 4 geometry items above:**
  1. Geometry-only F8 reprojection validation on training scenes (bounded reprojection error gate).
  2. Matched **raw single-view vs. integral-image** detection (RGB and thermal) using DINOv3 Full-MVR, `DinoUNetInspired`, and `YOLO11s`.
  3. **Single + integral fusion** (inspired by Youssef & Bimber 2024) and geometric multi-view DINOv3 feature aggregation.
  4. **Do NOT reopen** generic action-free DINO-WM experiments without verified temporal track supervision.
