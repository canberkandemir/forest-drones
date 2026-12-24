# LogXY Research History, Known Limitations & Continuation Guide

Reference manual for continuing LogXY research after Stage 9 selection and Stage 10 handover (`.claude/skills/logxy-cluster/`, Stage 10.11). Read [`AGENTS.md`](../../../../AGENTS.md) and [`SKILL.md`](../SKILL.md) before launching new experiments.

---

## 1. Repository Architecture & Key Entry Points

- **`src/forestpersons/`:** Canonical library covering DINOv3 Full-MVR + FCOS (`dinov3_detector.py`), `DinoUNetInspired` + Otsu thermal pseudo-masks (`segmentation/`), SAR IoU25/50/75 & FROC evaluation (`evaluation.py`), geometric AOS visibility/pose (`aos_visibility.py`, `aos_pose_correction.py`), multi-view consensus & multimodal fusion (`mr28_multiview_multimodal_fusion.py`), 3D volumetric simulation (`mr29_multiview_multimodal_simulation.py`, `mr30_aos_drone_swarm_simulation.py`), tracking (`mr20b_tracking.py`), online W&B guard (`experiment_tracking.py`), and portable runtime/paths (`runtime.py`, `paths.py`).
- **`scripts/`:** Training (`train_dinov3_mvr_fcos.py`, `train_dinov3_lora_mvr_fcos.py`, `train_dino_unet.py`), inference (`infer_logxy.py`), environment/checkpoint validation (`logxy_validate.py`), and milestone runners (`run_mr*.py`, `run_phase16c*.py`).
- **`configs/`:** `checkpoints.json` (`11` external weights + SHA-256), `portable.example.json`, `configs/hpc/` SLURM/portable templates, and `configs/final_selection/` (`30` selected, conditional, fallback, diagnostic, and rejected profiles).
- **`docs/` & `reports/`:** Authoritative experiment registry ([experiments.csv](../../../../docs/experiment_registry/experiments.csv)), master roadmap ([MASTER_RESEARCH_ROADMAP_2026-12-10.md](../../../../docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md)), canonical `225`-entry BibTeX bibliography ([references.bib](../../../../docs/literature/references.bib)), MR-13 consolidation (`7,133` normalized records), Stage 9 selection exports ([final_selection_20261213/](../../../../docs/benchmarks/final_selection_20261213/)), Stage 10.10 W&B audit ([reports/wandb_delivery/](../../../../reports/wandb_delivery/README.md)), and Stage 10.12 delivery record ([reports/delivery/](../../../../reports/delivery/README.md)).

---

## 2. Research History Summary (Phases 1–16C.7 & MR-02–MR-30)

1. **RGB Canopy Detection (Phases 1–16C.3):** `YOLO11s` (`train5000`) leads `ForestPersons holdout1200` (`AP50 0.9027`, `AP75 0.6247`, `R50 90.62%`, `FP 0.337`) over Frozen/LoRA DINOv3 Full-MVR FCOS (`AP50 0.8133/0.8199`, `AP75 0.2741/0.2657`, `10,000` paired bootstrap resamples). Standalone `block9` beat `full_mvr` on `clean_train400` (`AP 0.2061` vs `0.1748`). `ForestBelongings` confirmed `214`-frame distractor FPs remain low on `YOLO11s` (`1/214`, `0.47%`) vs legacy LoRA (`70/214`).
2. **Thermal Detection & Pseudo-Mask Segmentation (Phases 5–16C.7, MR-02, MR-23, MR-24):** On `ForestPersonsIR val600`, `LoRA 3000` (`R50 99.83%`, `AP75 0.6095`, `FP 0.365`) and `Frozen 3000` (`FP 0.232`) lead calibrated recall within `0.425` FP/image; `Thermal YOLO11s 1000` (`AP75 0.9435`) exceeds budget (`FP 0.482`). `DinoUNetInspired` with box-constrained Otsu thermal pseudo-masks calibrated in Phase 16C.7 (`FP50 0.3067`, `R50 95.50%`, `AP75 0.7938`) and proved `99.83%` R25/R50 in MR-24 alongside `99.7%` saved RGB DINOv3 IoU25 candidate coverage. MR-23 established standalone `DinoUNetInspired` outperforms single-stage joint `FCOS+seg` training.
3. **Cross-Dataset Transfer Collapse & Small-Target SAHI (Phases 15–16C.5, MR-26/26B):** On `ForestPersonsIR test1376` (`0/3` budget compliance, `0.440–0.725` FP) and independent tiny-target `AIResQ` (`<12 px` median box; `Recall50 0.76%–2.88%`, `1.36–1.91` FP), single-frame thermal transfer collapsed. Mixed 1:1 POP+IR replay with `full+2x2` SAHI lifted POP tiny-target IoU50 coverage to `96.8%` (`FP 0.455`, `5.1×` latency).
4. **Real AOS Multi-View Geometric Consensus & RGB–Thermal Fusion (MR-18A/B/C, MR-07, MR-25, MR-27A/B, MR-28):** On `Zenodo 4024677` (`30` positive + `10` empty reference views, `192` repeated GTs, protected `TEST` F0–F7/F9/F11 locked), 16-view thermal consensus (`geometry`) boosted `DinoUNetPseudo 16C.7` from single-view `82.29%` FROC25 (`0.483` empty FP) to **`99.48%` FROC25 / `97.50%` LOSO R25 / `0.333` FP25 / `0.000` empty FP**. Paired RGB LoRA integral rescue (`rescue`) reached **`98.83%` LOSO R25 / `0.5558` AP50 / `0.333` FP25**; alignment-tolerant WBF (`weighted`) reached `0.5847` AP50 at `0.400` FP25; pre-consensus per-view RGB refinement (`localize`) reached **`0.9080` AP50** but exceeded budget (`0.467 > 0.425`).
5. **Occlusion, Motion & Drone Swarms (MR-20A/B, MR-21, MR-22, MR-29, MR-30):** In volumetric 3D simulation, `1.2 m/s` target motion collapsed sequential static AOS (`0–11.1%` FROC25, `21` ghosts), whereas synchronized 16-drone observations (`sync`/`sync_weighted`, `18` moving GTs across `6` paired synthetic worlds) restored **`77.78%` FROC25 at `0.000` FP**. `2×2` SAHI rescued `50–70 m` / `75°` FoV altitude scaling (`0 → 66.7%` FROC25 in simulation). Observed ByteTrack-inspired / Kalman tracking preserved identities without hallucinating extrapolated detections (`IDF1 0.7617–0.7651`).

---

## 3. Non-Negotiable Benchmark Protocols

- Always separate **`IoU 0.25`** (SAR coarse detection) from **`IoU 0.50`** (`AP50`) and **`IoU 0.75`** (`AP75`), **pooled ranked `FROC@0.425`** from **held-out scene-mean `R25/FP25`**, and **observed track detections** from **Kalman extrapolations**.
- Keep real benchmarks strictly separate from synthetic 3D simulation stress tests and preserve empty-scene FP checks.
- Keep all protected test partitions (`ForestPersonsIR test1376` for unopened arms, `POP protected_test900`, `AOS F0–F7, F9, F11`) strictly locked from optimization/selection.
- Calibrate thresholds and Platt scores strictly on disjoint calibration folds/scenes, never on validation or test scenes.

---

## 4. Known Scientific & Operational Limitations (Stage 9 Audit)

See [`final_scientific_limitations.csv`](../../../../docs/benchmarks/final_selection_20261213/final_scientific_limitations.csv) (`30` profile-level caveats):

1. **No independent field validation (`C28`):** None of the 30 profiles has been validated on an operational SAR flight campaign (`field_validated: false`).
2. **Domain & tiny-target collapse:** Source-trained thermal models fail the `0.425` FP budget on `test1376` and collapse on independent sub-12 px `AIResQ` targets without altitude/sensor adaptation.
3. **Non-nested MR-28 calibration & unexported fold cutoffs (`C07–C09`):** Historical MR-28 Platt fits shared folds and empty controls (`10` scenes); rounded thresholds exist for `geometry`/`weighted`/`localize` in `mr28_scene_breakdown.csv`, while exact per-fold `rescue` cutoffs were not persisted (making independent external recalibration mandatory before deployment).
4. **Sensor & planar-depth sensitivity (`C25–C26`, MR-27B):** L-BLAST provides only a verified color stream (requiring an external hardware-synchronized thermal sensor), and planar multi-view projection failed under `±10%` depth bias (`Recall25` dropped from `1.000 → 0.000 / 0.0455` on 5 `O6` views).
5. **Simulation-only motion & coverage limits (`C13–C19`):** All `sync` / `sync_weighted` drone swarm and `MR-29` `2×2` SAHI `310 K` findings are synthetic; passive blind-spot AUROC (`0.0915–0.1360`) cannot certify unseen forest regions as person-free.
6. **Exposed `holdout1200` folders & missing `selective` linkage (`G24`):** RGB `holdout1200` images are image-disjoint within folders seen during `train5000`; legacy `selective` rule B depends on an external summary and unresolved historical W&B linkage.

---

## 5. Priority Research Continuation Tracks

1. **Nested site-disjoint calibration & uncertainty estimation:** Re-fit Platt calibration, operating cutoffs (`rescue`, `weighted`, `localize`), and empty-forest controls in strict nested site-disjoint splits across independent thermal + RGB campaigns, targeting budget-compliant (`<= 0.425` FP25) multimodal `localize`.
2. **Hardware-synchronized RGB + Thermal multi-drone validation:** Pair L-BLAST (or equivalent calibrated RGB payload) with a registered thermal core, hardware exposure timestamps, DEM/LiDAR ground-plane initialization, and controlled moving-person field trials to test `sync` / `sync_weighted` beyond simulation.
3. **High-altitude small-target thermal training & calibration:** Combine altitude-matched training (`AIResQ`-scale `<16 px` targets) with calibrated `2×2` / selective SAHI rather than relying solely on source-resolution inference.
4. **Archived optional CUDA/dataset tracks (outside internship closing scope):** Prepared cluster tooling (`configs/hpc/*`, `scripts/prepare_full_dataset_manifests.py`, `scripts/train_dino_unet.py` RGB) and deferred WiSARD (`MR-03` full 40.54 GB flight-disjoint split) / alternative CUDA detectors (`MR-12`: DEIMv2-L, D-FINE-S, RT-DETR-L, RF-DETR-S) remain available if dedicated NVIDIA HPC resources are allocated later.

### Publication Architecture-Combination Track (`11.12A–11.12E`)

Authoritative roadmap: [`docs/publication/PUBLICATION_RESEARCH_ROADMAP.md`](../../../../docs/publication/PUBLICATION_RESEARCH_ROADMAP.md) & [`publication_experiment_plan.csv`](../../../../docs/publication/publication_experiment_plan.csv).

- **Gates (never start any stage automatically — stop after each authorized stage for approval):**
  - `11.12A` — DINOvTree-Assisted RGB–Thermal Geometric Fusion: **`COMPLETED_AWAITING_APPROVAL`** (current authorized investigation, W&B `pjph63cd`, `frozen_winner_changed=false`).
  - `11.12B` — ConvNeXt-Tiny + ViT-S Complementary Fusion: **`PLANNED`** (awaiting individual approval).
  - `11.12C` — ViT-L SAT-493M + ViT-S Thermal Ensemble: **`PLANNED`** (awaiting individual approval).
  - `11.12D` — ViT-L SAT-493M + Cross-Modal Distillation: **`PLANNED`** (awaiting individual approval).
  - `11.12E` — Combined Architecture Benchmark and Final Selection: **`PLANNED`** (awaiting individual approval).
  - `11.13` — Submission and Peer Review: **`PLANNED`** (submission pending final review).
- **Mandatory completion requirements for every `11.12A–11.12E` run:** Live online W&B tracking (aggregate only), fixed SHA-256 verified checkpoints/caches, exact FP32 thermal probability maps, scene-disjoint calibration/evaluation, full metrics (`AP, AP25, AP50, AP75, Recall25, Recall50, Precision, F1, FROC25, FROC50, FP/image, empty FP`, scene/visibility breakdowns), common `0.425 FP/image` reference budget with actual operating-point FP reported separately, paired Holm–Bonferroni comparisons, honest negative/inconclusive preservation, zero fabricated metrics, strict protected `TEST` locks (`test1376`, `AOS F0–F7/F9/F11`, `POP protected_test900.json`, `AIResQ_Benchmark.zip`), and frozen winner preservation (`DINOv3 ViT-S/16 Web + Dino U-Net, 16C.7, min_area=64`).

---

## 6. Quick Offline Handover Verification

```bash
PYTHONPATH="src:." python -m pytest -q \
  tests/test_showcase.py \
  tests/test_scientific_review.py \
  tests/test_cluster_handover_tooling.py
```
