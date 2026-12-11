# LogXY Master Research Roadmap (Canonical — December 10, 2026)

**Date:** 2026-12-10  
**Authority:** Canonical active research roadmap for LogXY aerial person detection under dense vegetation. Supersedes future-action priorities in [`PHASE16C_RESEARCH_ROADMAP_2026-12-09.md`](PHASE16C_RESEARCH_ROADMAP_2026-12-09.md), which is preserved verbatim as historical evidence.  
**Machine-readable planning table:** [`docs/benchmarks/master_research_roadmap_2026-12-10.csv`](../benchmarks/master_research_roadmap_2026-12-10.csv)  
**Companion technical audits & extensions:**
- MALA & HPO audit: [`docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md`](../reports/mala_hyperopt_feasibility_audit_2026-12-10.md)
- WiSARD & Oliver Bimber / AOS audit: [`docs/reports/wisard_and_aos_literature_audit_2026-12-10.md`](../reports/wisard_and_aos_literature_audit_2026-12-10.md)
- Comprehensive Oliver Bimber portfolio review (205 unique records): [`docs/research/bimber_relevant_publications.md`](../research/bimber_relevant_publications.md), [`bimber_publication_screening.csv`](../research/bimber_publication_screening.csv), [`bimber_literature_to_experiment_matrix.csv`](../research/bimber_literature_to_experiment_matrix.csv)
- AOS Research Extension Plan (`MR-17`–`MR-22`): [`docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md`](AOS_RESEARCH_EXTENSION_2026-12-10.md)
- Checkpoint transfer inventory: [`docs/CHECKPOINT_TRANSFER_INVENTORY.md`](../CHECKPOINT_TRANSFER_INVENTORY.md)

---

## 1. Provenance Separation (Supervisor vs. Student vs. Evidence-Inferred)

1. **Explicit supervisor instructions (Dr. Davide Baroli, 2026-12-10):**
   - Provide the GitHub repository link, a Claude Code Markdown agent skill, data preparation, training/inference for best architectures, and CPU/GPU cluster job preparation for his 20-node cluster (exact GPU/VRAM/scheduler unconfirmed).
   - Investigate **MALA (Materials Learning Algorithms)** specifically for *"Inference hyper parmameter"* and *"Finevtuning"*; Davide also offered to send *"some hige case"* over the weekend (exact scope/meaning unconfirmed — do not invent contents).
   - Investigate the **WiSARD** visual–thermal dataset (`https://sites.google.com/uw.edu/wisard/`).
   - Review **Search and Rescue with Airborne Optical Sectioning** (`https://zenodo.org/records/4024677`) and Prof. **Oliver Bimber's** publication/AOS portfolio (`https://scholar.google.com/citations?hl=en&user=nmSh5i8AAAAJ&view_op=list_works&sortby=pubdate`).
2. **Student requirements (2026-12-10):**
   - Remove historical small-subset MacBook limitations by supporting **full official dataset execution** alongside historical subset reproduction across RGB, thermal, U-Net (`DinoUNetInspired`), Frozen DINOv3, LoRA, and YOLO11s.
   - Maintain incremental GitHub commits/CI, mandatory online W&B tracking/dashboards, and one coherent roadmap.
3. **Evidence-inferred priorities from Phases 1–16C.6:**
   - Fix `DinoUNetInspired` thermal pseudo-mask calibration transfer (`2.77` FP/img on `val600` despite `AP 0.6809 / AP75 0.8119`) via calibration-only post-processing before locked `test1376` evaluation (Phase 16C.7 — immediate next experiment).
   - Use **native Optuna + deterministic grid search** for CV HPO instead of forcing a DFT-coupled MALA wrapper (keep MALA isolated in a conditional materials/weekend track).
   - Gate WiSARD multimodal fusion on verified spatial alignment, and gate AOS raw-view multi-view detection on the 4 missing geometry/contour prerequisites.
   - Keep retired FCOS localization tweaks (GIoU/CIoU/DFL, generic NMS/FPN/box-refinement, TOOD, legacy stride-8 U-Net FCOS, confidence re-ranking, action-free DINO-WM) closed.

---

## 2. Reconciled Research History & Authoritative Baseline Snapshot

Phase-number reconciliation note: Phase 16C execution ran as **16C.1** (paired statistical validation, originally planning CSV 16C.6), **16C.2** (AIResQ locked thermal transfer, originally 16C.4), **16C.3** (capacity-matched block9+12 fusion, originally 16C.5), **16C.4** (unsupervised calibration across 10 shift cases), **16C.5** (POP thermal 2×2 SAHI tiled inference), and **16C.6** (causal `DinoUNetInspired` box-mask vs. Otsu thermal pseudo-mask). Never reuse these execution IDs.

### Verified Benchmark Summary (Protocols Kept Strictly Separate)

- **ForestPersons RGB `holdout1200` (1,200 imgs / 1,461 people; 10,000 paired folder bootstraps, Phase 16C.1):**
  - `YOLO11s train5000` (`0.04`): `AP 0.5710`, `AP75 0.6247 [0.5693, 0.6846]`, `Recall 0.9062`, `FP/img 0.3367`
  - `Frozen Full-MVR FCOS` (`0.59`): `AP 0.3628`, `AP75 0.2741 [0.2195, 0.3421]`, `Recall 0.8371`, `FP/img 0.3750`
  - `LoRA Full-MVR FCOS` (`0.59`): `AP 0.3660`, `AP75 0.2657 [0.2059, 0.3340]`, `Recall 0.8392`, `FP/img 0.3933`
  - *Conclusion:* Dominant DINOv3 gap is high-IoU localization (`YOLO − Frozen ΔAP75 = +0.3506`); RGB LoRA vs. Frozen difference is statistically uncertain. Released folders are proxy groups, not proven physical-scene isolation.
- **ForestPersonsIR Thermal `val600` & historically exposed `test1376` (Phases 5, 6, 16A.6):**
  - `val600`: `Thermal YOLO11s train1000` (`AP 0.7796 / AP75 0.9435 / Recall 0.9933 / FP 0.4817`), `LoRA train3000` (`AP 0.5780 / AP75 0.6095 / Recall 0.9983 / FP 0.3650`), `Frozen train1000` (`AP 0.5435 / AP75 0.5622 / Recall 0.9933 / FP 0.2250`).
  - `test1376` (1,376 imgs / 1,577 people; none met `<=0.425` FP/img): `Thermal YOLO11s train1000` (`AP 0.6172 / AP75 0.7147 / Recall 0.9594 / FP 0.7253`), `Frozen train1000` (`AP 0.3678 / AP75 0.2813 / Recall 0.8694 / FP 0.4397`), `LoRA train3000` (`AP 0.3769 / AP75 0.3335 / Recall 0.8662 / FP 0.5756`).
- **ForestPersonsIR `val600` `DinoUNetInspired` Causal Pilot (`train400`, `256×320`, Phases 16C.6 & 16C.7, `test1376` untouched):**
  - Phase 16C.6 `box_mask` (`fill=1.000`, `0.70/8/mean/0.05`): `AP 0.4610`, `AP75 0.3449`, `AR@100 0.5365`, `Recall 0.9783`, `FP/img 1.0267`, `FROC IoU75@0.425 0.4917`, `24.3 ms/img`.
  - Phase 16C.6 `thermal_pseudo_mask` (`fill=0.409`, `0.30/8/mean/0.60`): **`AP 0.6809`**, **`AP75 0.8119`**, **`AR@100 0.7585`**, `Recall 0.9550`, `FP/img 2.7700`, `FROC IoU75@0.425 0.8667`, `24.0 ms/img`.
  - **Phase 16C.7 calibration-only HPO (zero retraining, `cal100` `<=0.425` & `<=0.30` both selected same config):**
    - `thermal_pseudo_mask` (`0.30/64/p90/0.99`): **`FP/img 2.7700 → 0.3067` (`-88.93%`, passes `<=0.425`, misses `0.30` by `0.0067`)**, **`0` lost TPs** (`Recall 0.9550`, `IoU75 Recall 0.8733`, `R20 0.9718`, `R40 0.9703`, `Precision 0.7569`, `F1 0.8445`), ranked `AP 0.6673`, `AP75 0.7938`, `AR@100 0.7585`, `FROC IoU75@0.425 0.8733`, `24.1 ms/img` (`1208 MiB` MPS).
    - `box_mask` (`0.80/64/mean/0.97`): `FP/img 1.0267 → 0.2233` (`-78.25%`), `Recall 0.9817`, `AP 0.4866`, `AP75 0.3971`, `F1 0.8904`.
    - *Caveat:* `seq 052` still `0.695` FP/img (`pseudo`), `min_area=64` / `score_thr=0.99` hit grid boundary (tiny-target risk on high-altitude datasets), and `cal100`/`val600` were previously exposed in 16C.6 — **NOT deployment-ready** until multi-sequence calibration + locked `test1376` (`MR-10`).
- **POP High-Altitude Thermal `dev200` SAHI 2×2 Pilot (Phase 16C.5, `protected_test900` untouched):**
  - Strict zero-shot Frozen (`full → full+2x2`): `AP 0.0498 → 0.1591`, `AP75 0.0162 → 0.0967`, IoU50 coverage `34.3% → 80.1%`, tiny `<32px` cov50 `0.0% → 35.5%`.
  - Mixed 1:1 replay (`full → full+2x2`): `AP 0.2497 → 0.2791`, `AP75 0.1477 → 0.1990`, tiny `<32px` cov50 `61.3% → 96.8%`, tiny cov75 `3.2% → 32.3%`, cal-locked FP `0.645 → 0.455`, latency `0.25s → 1.28s/img`.
- **AIResQ Independent Thermal Benchmark (1,988 imgs / 2,643 people, median box `8.66×11.26 px`, Phase 16C.2):**
  - Locked source thresholds: `Thermal YOLO11s` (`0.02`: `Recall 0.02876` [76/2643], `AP 0.00722`, `FP 1.9125`), `Frozen` (`0.61`: `Recall 0.00757` [20/2643], `AP 0.00715`, `FP 1.3607`), `LoRA` (`0.58`: `Recall 0.00757` [20/2643], `AP 0.00267`, `FP 1.4874`). Extreme tiny-target/domain-shift failure.
- **Clean-B400 `block9` vs `blocks9_12` vs `full_mvr` (Phase 16C.3):** `block9` (`AP 0.2061`, `AP75 0.0729`, `FP 0.3117`) outperformed `blocks9_12` (`AP 0.1836`, `AP75 0.0589`); learned layer weighting retired.
- **Unsupervised Per-Sequence Calibration (Phase 16C.4):** Restored prevalence-matched RGB `eval200` arms into `<=0.425` FP/img; failed under thermal prevalence shift.
- **Interrupted / Blocked Items Retained:**
  - `clean-B400 LoRA` (interrupted at epoch 6/20 on 16 GB M4 MPS; resume candidate `4787ce97...` ready for ≥24 GB CUDA GPU).
  - `Thermal YOLO train3000` (interrupted epoch 1–2 on M4; CUDA candidate).
  - `NOMAD` zero-shot (manifests prepared; official Google Drive image quota blocked).
  - `AOS raw-view geometric multi-view` (local Stage-1 data verified; blocked on 4 missing terrain/virtual-camera/3D-contour items).
  - `DETR-R50` / `Deformable Faster R-CNN` / `DEIMv2-L` / `D-FINE-S` / `RF-DETR-S` (CUDA-dependent / license-gated / lower priority than supervisor-requested workstreams).

---

## 3. Master Ordered Research Roadmap (Priorities 0–9)

Full per-item specifications (15 fields each) live in [`docs/benchmarks/master_research_roadmap_2026-12-10.csv`](../benchmarks/master_research_roadmap_2026-12-10.csv).

| Priority | ID | Workstream / Work Item | Current Status | Hardware | Primary Gate / Stop Condition |
|---:|---|---|---|---|---|
| **0** | `MR-00` | Claude Code skill (`logxy-cluster`), HPC templates, full-dataset tooling, checkpoint transfer inventory & CI | **COMPLETED** (extended in this milestone) | Local CPU/GitHub | Verify all docs/scripts/CI green; real NVIDIA CUDA & Claude CLI runtime unverified locally |
| **1A** | `MR-01` | MALA technical feasibility audit & general-purpose HPO design | **COMPLETED** (read-only audit) | None (audit) | Direct MALA CV reuse rejected (DFT-coupled); native Optuna + deterministic grid adopted; separate conditional MALA track reserved for Davide's weekend cases |
| **1B** | `MR-02` | Phase 16C.7 `DinoUNetInspired` thermal pseudo-mask calibration-only inference HPO | **COMPLETED (VAL600 FP 2.77 → 0.3067, 0 LOST TPs; W&B `2nh0877g`)** | Local M4 MPS (~58 s) | Zero retraining; `test1376` untouched; passes aggregate `<=0.425` (`0.3067`, misses `0.30` by `0.0067`), but `seq 052` still `0.695` FP/img + historical `cal100`/`val600` exposure; multi-sequence calibration (`MR-10`) required before `test1376` |
| **2A** | `MR-03` | WiSARD official dataset documentation audit & Stage-W0 structural sample plan | **AUDIT COMPLETE / DOWNLOAD GATED** | Local / Cluster storage | Require explicit approval before downloading 971.6 MB sample or 40.54 GB full `WiSARDv1`; audit spatial alignment before any fusion claim |
| **2B** | `MR-04` | Comprehensive Oliver Bimber portfolio screening (205 unique records; 27/27 mandatory papers) & AOS Zenodo/JKU-ICG geometry audit | **COMPLETED (205 SCREENED; PARTIAL BLOCKER RELIEF)** | None (audit) | Preserves local `4024677`+`6382373`; Flight `F0` DEM/`LFR_SIMPLE` + `YOLO.zip` single-image thermal labels discovered; 17 flights still lack DEM/virtual-cam/3D contours |
| **2C / 4** | `MR-18` | AOS Optical/Geometric Image-Formation HPO (focal height/tilt, pose focus, aperture, view count `N`, AHE) via Grid/Optuna | **STAGE 18A COMPLETED (W&B `2kqnb1f6`); STAGE 18B GATED** | Local M4 MPS (7m10s) / Single GPU | Stage 18A (`574` `TRAIN+VALID` imgs, `TEST` untouched): `conAHE` boosted `DinoUNet` AP `2.90×` (`+3.78` empty FP) while hurting `MVR` AP & `YOLO` FP; `fpH` defocus hurt `MVR` on `6/6` scenes; `0/1264` `DinoUNet` TPs suppressed at `min_area=64`. Stage 18B (`F0` DEM + `LFR_SIMPLE`) gated on license/build |
| **3A** | `MR-05` | WiSARD locked RGB & thermal zero-shot cross-dataset benchmark | **PLANNED (DATA-GATED)** | Single CUDA GPU | Acquire & audit flight-disjoint `WiSARDv1`; evaluate source-locked checkpoints without target tuning; no fabricated visibility labels |
| **3B** | `MR-06` | WiSARD target calibration, bounded inference HPO (Optuna/Grid) & progressive fine-tuning (Frozen → LoRA → Dino U-Net → YOLO11s → mixed replay) | **PLANNED (DATA-GATED)** | External CUDA GPU(s) | Strict flight-disjoint calibration/val/test; always report source retention on ForestPersons/ForestPersonsIR |
| **4A** | `MR-07` | WiSARD 15,453 synchronized-pair RGB–thermal alignment audit & gated multimodal fusion | **PLANNED (ALIGNMENT-GATED)** | External CUDA GPU | Must pass `src/forestpersons/rgb_thermal_feasibility.py` registration gate; must beat strongest single modality on matched pairs |
| **4B** | `MR-08` | AOS published YOLOv3-SPP audit (`YOLO.zip`) & matched single vs. integral thermal benchmark (`SARAOS/img` vs `SARAOS/AOS`, `TRAIN+VALID`) + conditional 17-flight raw-RGB multi-view | **STAGE 1 COMPLETED (W&B `ok4uq5oa`); 17-FLIGHT RAW-RGB GATED** | Local M4 MPS (8m22s) | `YOLO.zip` (`7.96 GB`, MD5 verified) audited directly; `TEST` strictly locked (published YOLOv3-SPP JSONs `TEST`-only at `IoU=0.25`); raw `img` vs `AOS` unaligned (`med IoU 0.037–0.167`), label-free FFT PCC aligned `80` `TRAIN+VALID` pairs (`med IoU 0.757–0.920`); `A_single` beat `B_integral` on `Frozen/LoRA/YOLO` (`O1–O6` open winter canopy), `DinoUNet` preferred `B_integral`; 17-flight raw-RGB stays gated on JKU-ICG metadata |
| **4C** | `MR-17` | **Highest New AOS Priority:** Single + Integral Fusion (`10.3390/rs16040673`, Zenodo `10450971` MIT `Code.zip`) for DINOv3/Dino U-Net/YOLO | **STAGE 1 THERMAL COMPLETED (W&B `ok4uq5oa`); 3-CH RGB+IR GATED ON WISARD/F0** | Local M4 MPS (8m22s) | Official 3-ch demos reproduced (`SSIM 0.93–0.99`, `197.4 ms` MPS / `483.7 ms` CPU). Adapted thermal Bimber fusion (`72.6 ms`) beat `B_integral` & naive `C_simple` on `Frozen` (`AP 0.1167→0.2102`, `+61` TPs), `LoRA` (`0.1498→0.2493`, `+95` TPs), and `YOLO11s` (`0→158` TPs), but `LoRA A_single` still beat `D_bimber` on `AP75` (`0.1039` vs `0.0929`), `FROC50@0.425` (`0.4057` vs `0.2273`), and LOSO calibration; `DinoUNet` degraded (`-18` TPs) |
| **4D** | `MR-19` | Vision-Reasoning-Guided Occlusion Removal (`arXiv:2606.19985`) safety & detection pilot | **CONDITIONALLY GATED** | External CUDA GPU (≥24 GB) | Blocked until public code/weights/license verified; must audit hallucinated-person FPs on empty-forest negative controls |
| **5A** | `MR-20` | Motion-Aware Temporal Detection & Tracking (`trACT`, `IAOS` Zenodo `6966437`, `Through-Foliage Tracking` Zenodo `5680949`) | **PLANNED (DATA-GATED)** | Local / Single GPU | Requires verified timestamps/correspondence; evaluate moving targets strictly separately from stationary/unconscious missing persons |
| **5B** | `MR-21` | AOS-Domain Anomaly Detection & Weitefeld Strip Separation (`Nature Sci Data` 2026 Zenodo `15848419`; `Zenodo 7867080`) | **PLANNED (DATA-GATED)** | Local / Single GPU | Do not repeat single-frame RGB RX/EfficientAD; strictly separate anomaly alerts from confirmed person boxes |
| **5C** | `MR-22` | Controlled AOS Simulation (`MIT aos-simulation` / Magdeburg Gazebo 33k scenes) & 3D Visibility/Void Uncertainty (`arXiv:2611.04548`, `DeepForest`) | **PLANNED (FEASIBILITY)** | Single / ≥24 GB GPU | Controlled occlusion/FoV/aperture sensitivity & void uncertainty only; never equate synthetic AP to real UAV AP; swarms/events/peering remain conditional |
| **6A** | `MR-09` | External cluster intake & full-dataset ForestPersons RGB training (Frozen MVR, LoRA MVR, YOLO11s, Dino U-Net RGB) | **PREPARED (CLUSTER-GATED)** | External CUDA GPU(s) (≥24 GB for LoRA) | Run `/logxy-cluster audit` first; preserve official train/cal/val/test separation via `prepare_full_dataset_manifests.py`; FP32 reference first |
| **6B** | `MR-10` | External cluster full-dataset ForestPersonsIR thermal training (Frozen MVR, LoRA MVR, YOLO11s, Dino U-Net box & thermal pseudo-mask) | **PREPARED (CLUSTER-GATED)** | External CUDA GPU(s) | Strict sequence-disjoint multi-sequence calibration split; test `DinoUNetInspired` on locked `test1376` only after calibration gate passes |
| **6C** | `MR-11` | Interrupted `clean-B400 LoRA` completion (resume epoch 6/20 or clean restart) + parallel fine-tuning HPO (Optuna/Sobol job array) | **PREPARED (CLUSTER-GATED)** | External CUDA GPU (≥24 GB VRAM) | Verify optimizer/manifest/config digests of `4787ce97...` before `--resume`; otherwise restart clean-B400 LoRA arm under exact frozen protocol |
| **7** | `MR-12` | Retained original architecture baselines (DEIMv2-L DINOv3 ViT-S, RT-DETR-L 2-seed replication, D-FINE-S, Thermal YOLO `train3000`, DETR-R50 / DCN Faster R-CNN, RF-DETR-S, NOMAD) | **DEFERRED BEHIND P1–P6** | External CUDA GPU(s) | Lower priority than supervisor-requested HPO, WiSARD, AOS, and full-dataset core models; license/quota gates remain enforced |
| **8A** | `MR-13` | Phase 17 — Research Consolidation (cross-dataset statistics, acquisition-group generalization, visibility/pose/season/size synthesis, final reference selection) | **PLANNED** | CPU / Local | Consolidate all comparable benchmark families without mixing incompatible protocols; report both positive and negative outcomes |
| **8B** | `MR-14` | Phase 18 — Optimization & Deployment (CUDA/edge profiling, FP16/BF16, INT8 quantization, distillation/pruning, ONNX/TensorRT, Jetson if available) | **PLANNED** | External CUDA / Edge | Measure actual accuracy, FP/img, latency, memory, and energy on real target hardware; never extrapolate theoretical speedups |
| **9** | `MR-15` | Final Deliverables (reproducible repo, final checkpoint inventory, technical report, cumulative W&B workbook, slides, supervisor handover) | **PLANNED** | Local | Full auditability, verified W&B dashboards, clean GitHub history |
| **Cond.** | `MR-16` | Conditional MALA / Weekend Large-Scale Test Cases (*"hige case"*) | **ON HOLD (AWAITING SUPERVISOR INPUT)** | TBD | Keep isolated from CV pipeline until Davide specifies exact files, domain, and objective |

---

## 4. Completed Local Milestones (`MR-02`, `MR-18 Stage 18A`, `MR-08/MR-17 Stage 1`) & Next Bounded Experiments

- **Phase 16C.7 (`MR-02`) Completed (2026-12-11, W&B [`2nh0877g`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2nh0877g)):** [`docs/reports/phase16c7_dino_unet_calibration_2026-12-11.md`](../reports/phase16c7_dino_unet_calibration_2026-12-11.md). Cut `thermal_pseudo_mask` `val600` FP/image `2.7700 → 0.3067` (`-88.93%`) with `0` lost TPs (`Recall 0.9550`, `AP75 0.7938`, `24.1 ms/img`); protected `test1376` untouched.
- **MR-18 Stage 18A Completed (2026-12-11, W&B [`2kqnb1f6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2kqnb1f6)):** [`docs/reports/mr18a_aos_image_formation_sensitivity_2026-12-11.md`](../reports/mr18a_aos_image_formation_sensitivity_2026-12-11.md). Evaluated all 4 source-locked thermal detectors on `574` `Zenodo 6382373` `TRAIN+VALID` images (`TEST` untouched): `LoRA MVR` led Slice A ranked `AP` (`0.0710`), `DinoUNet (16C.7)` led `AP50`/`Recall` (`0.2952 / 0.5573`, `0/1264` TPs suppressed at `min_area=64`, `25.5 ms/img`), and `YOLO11s` collapsed zero-shot (`AP 0.0001`). `conAHE` had strong model-opposite effects (`DinoUNet AP 2.90×`, `+3.78` empty FP; `MVR AP` negative; `YOLO FP 14.7×`), and `fpH` defocus degraded Full-MVR on `6/6` scenes.
- **MR-08 / MR-17 Stage 1 Completed (2026-12-11, W&B [`ok4uq5oa`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ok4uq5oa)):** [`docs/reports/mr08_mr17_aos_single_integral_fusion_2026-12-11.md`](../reports/mr08_mr17_aos_single_integral_fusion_2026-12-11.md). Verified `YOLO.zip` (`7.96 GB`), `Code.zip` (`18.84 MB`), and `Data.zip` (`7.87 MB`), reproduced Youssef & Bimber (2024) 3-channel demos (`SSIM 0.93–0.99`, `197.4 ms` MPS / `483.7 ms` CPU), proved raw `SARAOS/img` vs. `SARAOS/AOS` are unaligned (`med IoU 0.037–0.167`), and aligned `80` `TRAIN+VALID` pairs (`60` pos `O1–O6` + `20` empty `F8`/`F10`; `TEST` strictly untouched) via label-free FFT PCC (`med IoU 0.757–0.920`). Adapted thermal Bimber fusion (`72.6 ms/img`) beat `B_integral` and naive `C_simple` on `Frozen` (`AP 0.1167→0.2102`, `AP75 1.94×`, `+61` net TPs), `LoRA` (`0.1498→0.2493`, `AP75 1.90×`, `+95` net TPs), and `YOLO11s` (`0→158` TPs, `6/6+`), **but** on `LoRA` (strongest model) `A_single` still led `AP75` (`0.1039` vs. `0.0929`), `FROC50@0.425` (`0.4057` vs. `0.2273`), and 6-fold LOSO (`R 0.300@FP 0.433` vs. `0.197@FP 0.450`), and `DinoUNet` preferred pure `B_integral` (`AP 0.0503` vs. `0.0382`, `-18` net TPs, `0/6` LOSO folds).
- **Next Bounded Approval-Gated Data Experiment:**
  1. **WiSARD (`MR-03` Stage-W0):** Download the `971.6 MB` single-flight `WiSARD` multimodal sample first for structural, annotation, and RGB–thermal spatial-alignment auditing before deciding on the `40.54 GB` full `WiSARDv1` release (`MR-05`/`MR-06`/`MR-07` — also the natural testbed for true 3-channel multispectral fusion).
- **Next External Cluster Action (once Davide runs `/logxy-cluster audit`):** **`MR-10` / `MR-09` / `MR-11`** (full-dataset `ForestPersonsIR` multi-sequence calibration for `DinoUNetInspired` before locked `test1376`, full `ForestPersons` RGB training, and `clean-B400 LoRA` completion on ≥24 GB CUDA GPU).
