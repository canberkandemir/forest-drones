# Stage 11.1 — Targeted Literature Review & Scientific Novelty Audit

**Date:** December 23, 2026
**Baseline bibliography:** `225` preserved canonical entries ([`docs/literature/references.bib`](../literature/references.bib))
**Extended publication bibliography:** `237` unique entries ([`references.bib`](references.bib); `12` newly verified entries cataloged in [`publication_references_delta.csv`](publication_references_delta.csv))
**Search log:** [`literature_search_log.csv`](literature_search_log.csv) (`10` systematic searches)
**Comparison table:** [`closest_publication_comparison.csv`](closest_publication_comparison.csv) (`17` closest publications)

> **Evidence Disclosure:** Review depth is tracked explicitly per source (`abstract_and_model_card`, `code_and_abstract_reviewed`, `metadata_and_doi_verified`, `metadata_only_needs_full_text`). Zero unverified technical claims or unsupported novelty claims are made. Before manuscript submission (Stage 11.12), every `metadata_only_needs_full_text` entry must undergo full-text inspection.

---

## 1. Ten-Topic Literature Synthesis

### 1.1 DINOv3 ViT-L SAT-493M & Satellite Pretraining
- Meta's **DINOv3** ([arXiv:2508.10104](https://arxiv.org/abs/2508.10104), Siméoni et al., TMLR 2026) introduced *Gram anchoring* to stabilize dense patch representations across long self-supervised schedules and released both web-scale (`LVD-1689M`) and geospatial (`SAT-493M`: 493M `512×512` Maxar RGB tiles at `0.6 m` GSD) checkpoints.
- **Official checkpoint verification:** For `SAT-493M`, Meta released **ViT-7B/16** and distilled **ViT-L/16** (`facebook/dinov3-vitl16-pretrain-sat493m`, resolving the supervisor's `"SAT-439M"` typo). **No official SAT-493M ViT-S/16 or ConvNeXt-Tiny exists.**
- **Local Phase 12 prior evidence** ([`phase12_satellite_vs_web_dinov3_2026-11-19.md`](../reports/phase12_satellite_vs_web_dinov3_2026-11-19.md)): On reduced-resolution `ForestPersons` RGB `train400`, `ViT-L SAT-493M` substantially trailed `ViT-L Web` under both Frozen Full-MVR FCOS (`AP 0.0738` vs. `0.1736`) and LoRA FCOS (`0.0656` vs. `0.1409`). However, its behavior with **`DinoUNetInspired` on thermal UAV/AOS imagery** remains untested — and because `SAT-493M` uses 0.6 m RGB satellite imagery, a domain mismatch risk remains high, making a negative result scientifically informative if properly controlled against `ViT-L Web`.

### 1.2 DINOv3 & U-Net-Inspired Thermal Person Detection
- **Dino U-Net** (Li et al., MICCAI 2026, [DOI:10.1007/978-3-032-38082-1_10](https://doi.org/10.1007/978-3-032-38082-1_10), `arXiv:2508.20909`) pairs frozen DINOv3 features with spatial priors and progressive U-Net decoding for high-fidelity medical segmentation.
- Recent remote-sensing DINOv3 adaptations include **ChangeDINO** (`arXiv:2511.16322`, building change detection; metadata-only) and **DinoSplat-OV** (`arXiv:2608.03023`, training-free open-vocabulary optical segmentation; metadata-only).
- In accessible arXiv/Crossref/Springer searches, **no published application of Dino U-Net to thermal UAV person detection or Airborne Optical Sectioning** was identified. *(Absence in accessible search is suggestive, not exhaustive proof — verify IEEE Xplore/Scopus directly prior to submission.)*

### 1.3 Boundary-Aware Segmentation Under Occlusion
- Explicit boundary-aware feature fusion already exists in remote sensing small object detection (e.g., Song et al., IEEE TGRS 2025, [DOI:10.1109/TGRS.2024.3514376](https://doi.org/10.1109/TGRS.2024.3514376)), and **Boundary IoU** (Cheng et al., CVPR 2021, [DOI:10.1109/CVPR46437.2021.01508](https://doi.org/10.1109/CVPR46437.2021.01508)) is the standard metric isolating contour quality from interior mask overlap.
- **Internal LogXY clue for Davide's hypothesis:** Under identical real AOS 16-view thermal consensus ([`mr28_unimodal_baselines.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv)), `dino_unet_pseudo_16c7` (Otsu silhouette pseudo-masks, mean train fill ratio `0.409`) scored **`FROC25 = 0.9948 / LOSO R25 = 0.9750`**, whereas `dino_unet_box_16c7` (identical architecture/images, rectangular box masks, fill ratio `1.000`) scored only **`0.1719 / 0.1734`**.
- **Critical anti-circularity rule:** Otsu pseudo-masks *cannot* be treated as independent ground truth to prove boundary recovery. Stage 11.8 must evaluate Boundary IoU on **synthetic ground-truth silhouettes** (`MR-29`/`MR-30`) and/or a **small independent human-annotated silhouette subset** on non-TEST AOS views, alongside score-calibration controls.

### 1.4 Dense Prediction vs. YOLO for Thermal UAV Detection
- Thermal UAV literature strongly favors modified lightweight YOLO detectors (attention blocks, P2 heads, strip convolutions; e.g., 2026 PLOS One / Scientific Reports papers screened in `literature_search_log.csv`) for real-time edge inference.
- Segmentation-based thermal pedestrian detection exists (e.g., *Computers & Electrical Engineering*, 2022, [DOI:10.1016/j.compeleceng.2022.107781](https://doi.org/10.1016/j.compeleceng.2022.107781); metadata-only), but **comparative evidence under calibrated multi-view AOS geometric consensus** — where dense FP32 probability maps preserve sub-threshold occluded candidates before box projection — is absent from standard single-frame YOLO benchmarks.

### 1.5 Airborne Optical Sectioning (AOS) & Geometric Multi-View Detection
- Core AOS literature (Schedl, Kurmi & Bimber: *Nature Machine Intelligence* 2020 [DOI:10.1038/s42256-020-00261-3](https://doi.org/10.1038/s42256-020-00261-3), *Science Robotics* 2021 [DOI:10.1126/scirobotics.abg1188](https://doi.org/10.1126/scirobotics.abg1188), *IEEE GRSL* 2022 [DOI:10.1109/lgrs.2021.3051718](https://doi.org/10.1109/lgrs.2021.3051718), *Scientific Reports* 2022 [DOI:10.1038/s41598-022-07733-z](https://doi.org/10.1038/s41598-022-07733-z), and Youssef & Bimber 2024 [DOI:10.3390/rs16040673](https://doi.org/10.3390/rs16040673)) establishes synthetic-aperture reconstruction, pose error reduction, and image-level single+integral fusion.
- **Note on venue fit:** Kurmi, Schedl & Bimber (2022) published *Pose Error Reduction for Focus Enhancement in Thermal Synthetic Aperture Visualization* directly in **IEEE GRSL** — strong empirical confirmation that AOS methodological improvements fit Plan A's scope.

### 1.6 RGB–Thermal Multimodal Fusion
- Prior AOS fusion operates primarily at the image level (pixel integration or VGG19+Tikhonov fusion). LogXY's MR-07 and MR-28 benchmarks demonstrated that **detection-level order matters** (`RGB rescue` after thermal consensus stays within `0.425` FP25 at `0.3333` with `R25 = 0.9883`, while `Refine first` reaches `AP50 = 0.9080` at `0.4667` FP25 — explicitly over budget).

### 1.7–1.8 Cross-Modal Teacher–Student Self-Distillation & Contrastive Distillation Loss
- **Crucial novelty constraint:** General cross-modal RGB→thermal representation transfer and contrastive distillation are **already established**:
  - **Xu et al. (CVPR 2017)**, [DOI:10.1109/CVPR.2017.451](https://doi.org/10.1109/CVPR.2017.451): Cross-modal RGB–thermal representation transfer for pedestrian detection.
  - **Tian, Krishnan & Isola (ICLR 2020, CRD)**, [arXiv:1910.10699](https://arxiv.org/abs/1910.10699): Mutual-information maximization via InfoNCE/NCE contrastive representation distillation, including cross-modal transfer.
  - **Liu et al. (IEEE TCSVT 2021)**, [DOI:10.1109/TCSVT.2021.3060162](https://doi.org/10.1109/TCSVT.2021.3060162): Deep cross-modal representation learning and distillation for illumination-invariant pedestrian detection.
  - **Kim & An (2025, CCMD)**, [arXiv:2511.01435](https://arxiv.org/abs/2511.01435) ([DOI:10.48550/arXiv.2511.01435](https://doi.org/10.48550/arXiv.2511.01435)): RoI supervised contrastive + multi-level feature distillation from an RGB teacher to a thermal-only student.
- **What *could* be novel (Stages 11.6–11.7):** Distilling from an **unoccluded/clean thermal teacher** into an **AOS integral or multi-view occluded student** — *only if* exact inputs, spatial alignment (`2–4 px` residual uncertainty), negative-pair definition across repeated views, and superiority over both **non-distilled student** and **simple L2/cosine feature KD** are demonstrated.

### 1.9 DINOvTree & Forest Representation Learning
- **DINOvTree** (Endres, Laliberté, Rolnick & Ouaknine, 2026, [arXiv:2603.23669](https://arxiv.org/abs/2603.23669), [`RolnickLab/DINOvTree`](https://github.com/RolnickLab/DINOvTree)) introduces the `BIRCH-Trees` benchmark and uses DINOv3 with cross-attention multi-task heads to predict **tree height and species from tree-centered RGB UAV crowns**.
- **Relevance assessment:** Low-to-moderate direct transfer to thermal human detection due to strong task and modality shift. Worth a zero-GPU code audit (Stage 11.4) for cross-attention head design or background-foliage cues before spending GPU compute.

### 1.10 ViT vs. ConvNeXt-Tiny in Remote Sensing
- **ConvNeXt** (Liu et al., CVPR 2022, [DOI:10.1109/cvpr52688.2022.01167](https://doi.org/10.1109/cvpr52688.2022.01167)) modernized pure hierarchical ConvNets; Meta provides **`facebook/dinov3-convnext-tiny-pretrain-lvd1689m`** (`~27.8M` params, **web LVD-1689M only**).
- Remote-sensing benchmarks report competitive accuracy/speed trade-offs for ConvNeXt relative to ViT, making Stage 11.5 a strong supporting ablation (local edge bias vs. global self-attention, latency/memory efficiency) when strictly matched on `LVD-1689M` pretraining.

---

## 2. Novelty Audit Verdict (Summary of `publication_novelty_matrix.csv`)

| ID | Research Question | Verdict | Key Action Required |
|---|---|---|---|
| **Q1** | `SAT-493M + Dino U-Net` on thermal/AOS | Unproven; high negative-result risk, publishable if well controlled | Stage 11.2 (verify official SAT norm) |
| **Q2** | Satellite pretraining vs. ViT-L scale | Essential methodological control (not standalone novelty) | Stage 11.3 (`ViT-L Web` arm mandatory) |
| **Q3** | Boundary recovery explains Dino U-Net AOS lead | **Most promising publishable hypothesis** (if proven non-circularly) | Stage 11.8 (independent GT silhouettes, never Otsu) |
| **Q4** | `Thermal → AOS` contrastive distillation | General method **not novel**; AOS-specific variant potentially novel | Stages 11.6–11.7 (freeze spec + beat L2 KD) |
| **Q5** | `ViT-S` vs. `ConvNeXt-Tiny` | Supporting backbone ablation | Stage 11.5 (matched `LVD-1689M`) |
| **Q6** | `DINOvTree` transfer relevance | Low-to-moderate relevance; audit first | Stage 11.4 (CPU code review) |

See full details in [`publication_novelty_matrix.csv`](publication_novelty_matrix.csv) and [`publication_experiment_plan.csv`](publication_experiment_plan.csv).
