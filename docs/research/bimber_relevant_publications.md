# Comprehensive Oliver Bimber Publication Portfolio Review for LogXY

**Date:** 2026-12-10  
**Target Researcher:** Univ.-Prof. Dr. Ing. habil. Oliver Bimber (Institute of Computer Graphics, Johannes Kepler University Linz; ORCID `0000-0001-9009-7827`; OpenAlex `A5087799706`; Semantic Scholar `1683711`)  
**Auditable Screening Table (all 205 unique records):** [`docs/research/bimber_publication_screening.csv`](bimber_publication_screening.csv)  
**Literature-to-Experiment Matrix (29 actionable AOS papers):** [`docs/research/bimber_literature_to_experiment_matrix.csv`](bimber_literature_to_experiment_matrix.csv)  
**AOS Research Extension Plan:** [`docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md`](../planning/AOS_RESEARCH_EXTENSION_2026-12-10.md)

---

## 1. Retrieval Coverage & Deduplication Audit (Honest Boundaries)

| Source | Retrieval Status | Records Retrieved | Notes / Access Limitations |
|---|---|---:|---|
| **Semantic Scholar Graph API** (`authorId: 1683711`) | Accessible & verified | 220 | Covers Oliver Bimber's full career (1990s–2026), h-index 36 |
| **Crossref REST API** (`query.author=Oliver+Bimber`, strict exact-author filter) | Accessible & verified | 176 | Verified DOI records across IEEE, ACM, Springer/Nature, MDPI, Eurographics |
| **JKU-ICG/AOS Official README** (`github.com/JKU-ICG/AOS`) | Accessible & verified | 29 | Complete curated 2018–2026 AOS publication list + official Zenodo dataset DOIs |
| **arXiv Export API** (`au:bimber` + exact 2026 IDs) | Accessible & verified | 25 | Verified full abstracts & submission dates through Nov 2026 (`arXiv:2611.04548`) |
| **ORCID Public API** (`0000-0001-9009-7827/works`) | Accessible & verified | 5 | Verified author identity; sparse public works list on ORCID |
| **Google Scholar** (`user=nmSh5i8AAAAJ`, ~254 records reported) | Not scraped directly | 0 | Automated access restricted; not bypassed per policy |
| **DBLP** (`pid/b/OliverBimber.xml`) | Blocked by anti-bot challenge | 0 | Served proof-of-work bot check (`Making sure you're not a bot!`); not bypassed per policy |
| **OpenAlex** (`A5087799706`, 312 works reported) | Author verified; `/works` returned HTTP 401 | 0 | Author identity/ORCID verified; works pagination required API key |
| **Total Raw Records Retrieved** | — | **455** | Deduplicated by non-arXiv DOI → arXiv ID → normalized title |

### Deduplicated Screening Summary

- **Unique verified publications screened:** **205** (representing **~80.7%** of the ~254 Google Scholar count, and **100% [29/29]** of the official `JKU-ICG/AOS` 2018–2026 portfolio including **27/27** mandatory candidate papers).
- **Unresolved / unindexed gap:** Approximately **49** remaining Google Scholar entries (typically workshop abstracts, patents, keynote/panel entries, local technical reports, or DBLP-only posters) were not directly retrieved because Google Scholar, DBLP (bot-check), and OpenAlex `/works` (HTTP 401) were not bypassed. We therefore do **not** claim all ~254 Scholar entries were screened.
- **Classification breakdown across 205 unique records:**
  - **Class A (Directly relevant to person/SAR aerial detection):** `12`
  - **Class B (Relevant enabling methodology — geometry, visibility, pose, FoV, anomaly, 3D void/foliage):** `10`
  - **Class C (Conditional future AOS extensions — swarms, event cameras, wildfire, ground peering, nesting, path planning):** `7`
  - **Class D (Pre-AOS theoretical background — light fields, coded aperture, view interpolation, gigaray rendering):** `14`
  - **Class E (Irrelevant — spatial AR, displays, projector-camera systems, microscopy, HCI, cultural heritage):** `162`
- **Screening depth breakdown:** `7` abstract + release/code/README reviewed (`abstract_and_release_code_reviewed`), `60` abstract reviewed (`abstract_reviewed`), `138` metadata/title screened (`metadata_screened`).

---

## 2. Top 10 Papers Ranked by Practical Usefulness to LogXY

| Rank | ID | Year | Verified Title & Identifier | Class | Why It Directly Addresses LogXY's Bottlenecks |
|---:|---|---:|---|---|---|
| **1** | `BIM-004` | 2024 | *Fusion of Single and Integral Multispectral Aerial Images* (`10.3390/rs16040673`; `arXiv:2311.17515`; Zenodo `10210035` & `10450971`) | A | Directly attacks LogXY's core trade-off: single views keep sharp spatial boundaries for high-IoU `AP75`, while integral views suppress canopy occlusion. MIT-licensed PyTorch `Code.zip` (`18.84 MB`) available. |
| **2** | `BIM-010` | 2020 | *Search and Rescue with Airborne Optical Sectioning* (*Nat. Mach. Intell.* `10.1038/s42256-020-00261-3`; Zenodo `4024677`) | A | **Key new discovery:** `YOLO.zip` (`7.96 GB`, CC BY 4.0 + MIT eval code) contains **labeled single-view thermal frames (`SARAOS/img/`)** alongside integral frames (`SARAOS/AOS/`), plus precomputed YOLOv3-SPP test JSONs & weights. Plus `JKU-ICG/AOS` hosts Flight `F0`'s DEM + `LFR_SIMPLE` renderer. |
| **3** | `BIM-006` | 2022 | *Combined Person Classification with Airborne Optical Sectioning* (*Nat. Sci. Rep.* `10.1038/s41598-022-07733-z`; Zenodo `6382373` & `5013640`) | A | Source of our local `5.03 GB` paired RGB+thermal integral dataset (`9,612` pairs across 18 scenes); filenames explicitly encode `focalPlaneHeight`, `XTilt`, `YTilt`, rotation, and `AHE`, enabling zero-download focal-plane sensitivity analysis. |
| **4** | `BIM-013` / `BIM-014` | 2020 / 2021 | *Fast Automatic Visibility Optimization* (`10.1109/lgrs.2020.2987471`) & *Pose Error Reduction for Focus Enhancement* (`10.1109/lgrs.2021.3051718`) | B | Turns Davide's "inference hyperparameter optimization" request into a principled **image-formation HPO** problem: optimizing focal plane height/tilt and pose focus via occlusion-invariant target variance (Grid/Optuna) *before* detection. |
| **5** | `BIM-002` | 2026 | *Vision-Reasoning-Guided Occlusion Removal from Light Fields* (`arXiv:2606.19985`) | A | Combines LFI geometric occlusion suppression with VLM conditional semantic priors + multi-sample fusion. High potential for blurry integral restoration, **strictly gated on hallucination auditing** (never treat VLM-hallucinated people as detections). |
| **6** | `BIM-001` | 2026 | *An aerial color image anomaly dataset for search missions in complex forested terrain* (*Nat. Sci. Data* `10.1038/s41597-026-07101-w`; Zenodo `15848419`) | A | Formal peer-reviewed publication of the **Weitefeld** DLR MACS dataset already piloted in LogXY, clarifying anomaly vs. person semantics across 18 aerial strips. |
| **7** | `BIM-003` | 2026 | *trACT: temporal revelation Airborne Camera Trap* (`arXiv:2610.09417`) | A | Real-time Temporal Max Pooling (TMP) on stabilized hovering drone video to reveal subtle ground motion under clutter. Strong moving-target complement, **must be evaluated separately from stationary/unconscious missing-person SAR**. |
| **8** | `BIM-015` | 2022 | *On the Role of Field of View for Occlusion Removal with Airborne Optical Sectioning* (`arXiv:2204.13371`) | B | Unlocks **MIT-licensed WebGL `aos-simulation`** + **Gazebo thermal/depth AOS simulator** (`bostelma/gazebo_sim`) + **33,000 simulated forest scenes** (100/200 trees/ha, known person poses/positions) for controlled occlusion & aperture sweeps. |
| **9** | `BIM-005` | 2023 | *Synthetic Aperture Anomaly Imaging for Through-Foliage Target Detection* (*Remote Sens.* `10.3390/rs15184369`; Zenodo `7867080`) | A | Tests anomaly detection in the *synthetic-aperture integral domain* rather than single RGB frames (where our prior RX/EfficientAD failed). Strictly separate anomaly scores from confirmed person boxes. |
| **10** | `BIM-007` / `BIM-008` | 2022 | *Inverse Airborne Optical Sectioning* (`10.3390/drones6090231`; Zenodo `6966437`) & *Through-Foliage Tracking* (`10.34133/2022/9812765`; Zenodo `5680949`) | A | Two complementary moving-target paradigms: hovering-drone Radon-filtered IAOS (`79.2 MB` dataset+code) and 10-camera 1D array tracking (`361 MB` dataset). Replaces retired action-free `DINO-WM`. |

---

## 3. Deep Methodological Audits (Sections 6–13)

### 3.1 Single + Integral Multispectral Fusion (`BIM-004`, Highest Priority)
- **Verified releases:** Paper open access at `https://doi.org/10.3390/rs16040673` (`arXiv:2311.17515`); companion data at `Zenodo 10210035` (`Data.zip`, `7.87 MB`, CC BY 4.0) and PyTorch code at `Zenodo 10450971` (`Code.zip`, `18.84 MB`, CC BY 4.0 / MIT code license).
- **Method & limitation:** Hybrid model- and learning-based multi-channel fusion maximizing image-quality salience metrics (MI, VIF, PSNR) without manual blending weights. **Crucial finding:** `Data.zip` (`7.87 MB`) contains small qualitative sample scenes (wildfire, person, nesting) — **not** a large annotated bounding-box detection benchmark. Furthermore, superior MI/VIF/PSNR does **not** automatically guarantee higher COCO detection `AP`/`AP75`.
- **LogXY opportunity (`MR-17`):** Evaluate the MIT-licensed fusion network as a frozen preprocessing stage (and compare against naive channel/late fusion) on **verified common-coordinate pairs** (AOS Flight `F0` single+integral renders, `YOLO.zip` matched thermal `img` vs `AOS` splits, and alignment-verified WiSARD RGB+thermal pairs) using Frozen/LoRA Full-MVR, `DinoUNetInspired`, and `YOLO11s`.

### 3.2 AOS Image Formation vs. Detector Inference vs. Fine-Tuning HPO (`BIM-013`, `BIM-014`, `BIM-015`, `BIM-021`)
Separates optimization into three distinct layers (all using **deterministic Grid Search** or **native Optuna** per our MALA audit — never forcing DFT-coupled MALA):
1. **Optical & Geometric Image Formation (`MR-18`):** Focal-plane height/X-tilt/Y-tilt (`BIM-013`, variance objective), focus-driven pose refinement (`BIM-014`), synthetic aperture size / view count `N` (`BIM-021`), camera FoV (`BIM-015`), integration window & AHE normalization. *Zero-download starter:* mine focal-plane height/tilt sensitivity directly from `Zenodo 6382373` filenames already on disk (`SiteName_rot_height_xtilt_ytilt_AHE.png`), plus `LFR_SIMPLE` on Flight `F0` DEM.
2. **Detector Inference Hyperparameters (`MR-02` / Phase 16C.7):** `mask_threshold`, `min_area`, component score aggregation (`DinoUNetInspired`), SAHI tile grid/overlap (`POP`/`AIResQ`/`WiSARD`).
3. **Model Fine-Tuning Hyperparameters (`MR-11`):** `lr_head`, `lr_lora`, `lora_rank`, `replay_ratio`, `image_size`, `epochs` via parallel cluster arrays.

### 3.3 Vision-Reasoning-Guided Occlusion Removal (`BIM-002`, `arXiv:2606.19985`)
- **Verified method:** Multi-view Light Field Integration (LFI) suppresses occluders geometrically → a VLM acts as a conditional semantic prior to restore degraded structures → multi-sample fusion aggregates multiple hypotheses to curb hallucinations (tested on `4-Syn` synthetic light fields).
- **Critical SAR safety guardrail (`MR-19`):** Must strictly distinguish **observed geometric reconstruction** from **VLM-generated/hallucinated pixels**. Any person box detected solely from unsupported generative hallucination must be flagged as a **hallucinated false positive**, never operational evidence of a missing person. Evaluate ΔTP, ΔAP75, and ΔHallucinated-FP on empty-forest negative controls once public code/weights are released.

### 3.4 AOS Geometry & Newly Partially-Resolved Blockers (`JKU-ICG/AOS` & Zenodo `4024677`/`6382373`)
Inspecting `JKU-ICG/AOS` (`stable_release`) and `Zenodo 4024677` `README_v2.md` revealed **two major partial resolutions**:
- **Partially resolved #1 (Single-view thermal annotations):** `Zenodo 4024677/YOLO.zip` (`7.96 GB`, CC BY 4.0 + MIT eval scripts) contains **both** `./data/SARAOS/AOS/` (integral thermal) **and** `./data/SARAOS/img/` (**labeled single-view thermal frames** across TRAIN/VALID/TEST), plus precomputed YOLOv3-SPP JSON predictions and weights!
- **Partially resolved #2 (Flight `F0` DEM + AOS renderer + `6382373` focal metadata):** `JKU-ICG/AOS` hosts `AOS for Own Projects/LFR/data/F0/{DEM, images_ldr, poses}` and `LFR_SIMPLE/{pyaos.pyx, LFR_utils.py, setup_Unix.py}` (note non-commercial code license), and `Zenodo 6382373` filenames explicitly encode focal-plane height/tilt/rotation/AHE.
- **Still unresolved (requires Prof. Oliver Bimber / JKU-ICG):** (1) DEM terrain meshes + COLMAP transforms for the remaining **17 of 18** flights, (2) exact virtual-camera intrinsics/extrinsics linking `RAW_lowresRGB.zip` (`4024677`) to `Integral Images.zip` (`6382373`), (3) original 3D person contours or raw-RGB frame annotations, and (4) exact source-frame selection/ordering and integral intensity normalization parameters.

### 3.5 AOS Simulation (`BIM-015`, `MR-22`)
- **Verified open tools:** MIT-licensed WebGL `JKU-ICG/aos-simulation` (`tensorware/aos-simulation`), Magdeburg **Gazebo thermal+depth AOS simulator** (`github.com/bostelma/gazebo_sim`), and **33,000 pre-computed simulated scenes** (100 & 200 trees/ha, randomized person poses/positions, sun angles, ambient temperatures) linked from `JKU-ICG/AOS/AOS Simulation`.
- **Use & boundary:** Ideal for controlled causal ablations (occlusion density, FoV, view count `N`, synthetic-to-real fine-tuning), **never** equated to real UAV benchmark AP.

### 3.6 Temporal Detection & Tracking (`BIM-003`, `BIM-007`, `BIM-008`, `MR-20`)
- Contrasts sharply with our retired action-free `DINO-WM` (Phase 16B): `trACT` (Temporal Max Pooling on stabilized hovering video), `IAOS` (Radon-filtered temporal integration on hovering video, `Zenodo 6966437`), and `Through-Foliage Tracking` (10-camera 1D array, `Zenodo 5680949`) exploit explicit physical motion/geometry rather than generic latent forecasting.
- **Strict SAR rule:** Evaluate moving-target temporal methods **strictly separately** from stationary-person detection — motion-dependent detectors cannot cover unconscious or immobile missing persons.

### 3.7 AOS Anomaly Detection (`BIM-001`, `BIM-005`, `BIM-020`, `MR-21`) & 3D Forest Sensing (`BIM-016`, `BIM-017`, `BIM-018`, `MR-22`)
- **Anomaly:** Do not repeat failed single-frame RGB RX/EfficientAD/Patch-kNN. Only test synthetic-aperture-domain anomaly scoring (`Zenodo 7867080`) or Weitefeld strip separation (`BIM-001`, `Zenodo 15848419`), always keeping anomaly alarms distinct from confirmed person boxes.
- **3D Sensing:** `DeepForest` (`BIM-018`) and `Predicting Void Points` (`BIM-017`, `arXiv:2611.04548`) motivate **unobserved-region / void uncertainty maps** to distinguish genuinely empty ground from heavily occluded canopy (avoiding false "area clear" declarations in SAR), while keeping full 3D biomass reconstruction outside our immediate 2D detection scope. Event cameras (`BIM-023`), drone swarms (`BIM-026`, `BIM-027`), and robot-dog peering (`BIM-024`) stay conditional on dedicated data/hardware.

### 3.8 Class D — Pre-AOS Theoretical Background (14 Screened Papers, 2011–2019)
Screening Oliver Bimber's pre-2018 portfolio identified 14 relevant computational-photography & light-field background papers (see `BIM-030`–`BIM-043` in `bimber_publication_screening.csv`), including *Voxelizing Light-Field Recordings* (Eurographics 2019), *Optimized Sampling for View Interpolation in Light Fields* (CVIU / Eurographics 2018), *Nonuniform Spatial Deformation of Light Fields* (ACM TOG 2017), *Generalized Depth-of-Field Light-Field Rendering* (2016), *Active Guidance for Light-Field Photography* (2015), *Coded Exposure HDR Light-Field Video* (2013), *Rendering Gigaray Light Fields* (2013), *Light-Field Retargeting* (2011–2012), and *Adaptive Coded Aperture Photography* (2011). The remaining 162 papers (`BIM-044`–`BIM-205`, Class E) cover spatial augmented reality, projector-camera displays, light-field microscopy, optical see-through displays, cultural heritage, and HCI, and are excluded from LogXY.
