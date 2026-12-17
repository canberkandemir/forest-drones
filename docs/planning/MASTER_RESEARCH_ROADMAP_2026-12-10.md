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

### Search-and-Rescue (SAR) Evaluation Priorities & Extended Metric Protocol (Adopted 2026-12-11)
Because LogXY targets aerial **search and rescue under dense vegetation**, all new and future experiments (starting with **MR-18C** and explicitly applying to **`MR-23`** and subsequent studies) prioritize:
1. **Recall under fixed false-positive budgets** (`0.15`, `0.25`, `0.30`, `0.35`, and `0.425` FP/image).
2. **Detection of heavily occluded and small people**.
3. **Generalization across independent scenes** (strictly separating global descriptive, `TRAIN → VALID`, and fold-averaged LOSO metrics).
4. **Sufficient spatial localization** (desirable, secondary to reliable person detection).
5. **Computational efficiency** (reconstruction, pose/image-formation, and detector wall latency + peak memory).

Implemented backward-compatibly in `src/forestpersons/evaluation.py` (`evaluate_sar_detection_suite` & `evaluate_froc_at_iou`):
- Report standard COCO `AP` (`0.50:0.05:0.95`), `AP50`, `AP75`, `AR@100` alongside **strictly separate `AP25`** (never mixed into COCO `AP` and never interpreted as a model improvement simply from lowering IoU).
- Perform **independent one-to-one greedy matching and separate FP accounting** at `IoU ∈ {0.25, 0.50, 0.75}` (`Recall@IoU25/50/75`, `Precision`, `F1`, `FP/image`).
- Report independent **`FROC@IoU25` and `FROC@IoU50`** at `0.15`, `0.25`, `0.30`, `0.35`, and `0.425` FP/image.
- Report **center localization error** (median/mean pixels & normalized by GT diagonal) and **predicted-to-GT bounding-box area ratio** on matched true positives.

#### Historical & Active Verified Benchmark Snapshot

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

## 2B. Updated Active Final Roadmap & Scope Transition (December 13, 2026)

Following supervisor Dr. Davide Baroli's direction and completion of `MR-29`, the active final research and handover roadmap is:

1. **`MR-22`** — AOS Simulation & Occlusion Uncertainty — **COMPLETED** (`2026-12-12`, W&B `9t8ss48p`)
2. **`MR-27A`** — Official AOS Dataset Audit (`13` official datasets, local `4024677` + `6382373` cross-modal verification) — **COMPLETED** (`2026-12-13`, W&B `230htgy0`)
3. **`MR-07`** — Multi-Modal RGB–Thermal Fusion (`Zenodo 6382373` + `4024677`, `71`-sheet workbook) — **COMPLETED** (`2026-12-13`, W&B `tirxjvx6`)
4. **`MR-28`** — Multi-View + Multi-Modal Fusion (`Zenodo 4024677` `40` ref vps / `564` views, Max-Recall & Max-Localization pipelines, `73`-sheet workbook) — **COMPLETED** (`2026-12-13`, W&B `pjtfkxn9`)
5. **`MR-29`** — Multi-View + Multi-Modal RGB–Thermal Simulation (`102` paired volumetric scenes / `1,632` views, 33k GDrive primary-source audit, `7` checkpoints, Systems `A–H`, `2×2` SAHI, blind-spot & motion stress, `75`-sheet workbook) — **COMPLETED** (`2026-12-13`, W&B `r8w4sb31`)
6. **`MR-30`** — AOS Drone Swarm Simulation — **COMPLETED** (2026-12-13, [technical report](../reports/mr30_aos_drone_swarm_simulation_2026-12-13.md), W&B `zqkt5yzp`)
7. **`MR-27B`** — AOS Camera Compatibility & Geometric Robustness — **COMPLETED** (2026-12-13, [technical report](../reports/mr27b_camera_compatibility_2026-12-13.md), W&B `05035byl`)
8. **`MR-13`** — Final Benchmark Consolidation — **COMPLETED** (2026-12-13, [technical report](../reports/mr13_final_benchmark_consolidation_2026-12-13.md), 110 sheets, W&B `za4goo6z`)
9. **Final Model & Pipeline Selection** — **COMPLETED** ([selection record](../reports/final_model_pipeline_selection_2026-12-13.md), 116 sheets, W&B `iyz4y6n0`)
10. **`MR-15`** — Final Project Handover — **10.10–10.11 COMPLETE · 10.12 PACKAGED & HELD (AWAITING DELIVERY)**. Follow the [handover sequence](#handover-sequence).

> **Archived / Outside Active Scope (per Supervisor Direction, Preserving All Completed Artifacts & Configs):**
> HPC cluster training, full-dataset training (`MR-09`, `MR-10`, `MR-11`), retraining, memory optimization, INT8/FP16 quantization, latency optimization, physical drone experiments, and edge deployment (`MR-14`) are **outside active project scope**. All previously completed cluster handover documentation, Claude Code skill (`logxy-cluster`), `configs/hpc/*` templates, and full-dataset manifests/scripts remain preserved verbatim for reference.

---

## Handover sequence

Stages 10.1–10.11 are complete and verified; Stage 10.12 deliverables are packaged and SHA-256 verified locally outside Git and held pending explicit researcher release/submission authorization. Each sub-stage depends on completion of its predecessor. Apply the [permanent writing standards](REPORT_WRITING_STANDARDS.md) throughout.

### 10.1 Complete Literature & Bibliography Audit

Completed for accessible sources on 2026-12-14. See the [audit](../literature/bibliography_audit_report.md) and [open cases](../literature/missing_unverified_references.csv).

- Recover all papers from Davide's original internship research PDF.
- Recover subsequently recommended academic papers and technical resources.
- Include all papers studied, investigated, implemented or adapted throughout the project.
- Include literature associated with unsuccessful experiments.
- Include dataset papers and official dataset sources.
- Include relevant GitHub repositories and camera documentation.
- Verify titles, authors, publication years, DOI and official URLs.
- Distinguish literature-only studies from implemented methods.
- Build a complete shared `references.bib`.
- Identify inaccessible or unverified sources explicitly.

### 10.2 Complete Research History & Evidence Mapping

Completed on 2026-12-14. Review the [evidence audit](../report_preparation/research_history_evidence_mapping_report.md) and [technical blueprint](../report_preparation/technical_report_blueprint.md) before writing.

- Map every major research topic to relevant literature.
- Map experiments to code, checkpoints and configuration files.
- Map conclusions to verified benchmark evidence.
- Map figures and tables to source artifacts.
- Include successful and unsuccessful research.
- Include mathematical formulations and algorithm explanations.
- Distinguish supervisor recommendations from project-specific investigations.
- Prepare the complete report structure.

### 10.3 Professional GitHub README & Visual Research Showcase

Completed on 2026-12-14. The [README](../../README.md), [gallery](../showcase/README.md), [validation record](../showcase/validation.md) and [asset manifest](../showcase/asset_manifest.csv) cover the full research sequence. Keep restricted examples local. No new experiments or report writing.

### 10.4 Final Technical Research Report

Completed on 2026-12-14 for internal review. The [build notes](../../reports/technical/README.md) and [validation counts](../../reports/technical/summary.json) document the revised 118-page LaTeX report with 27 chapters and six appendices. No public release of the manuscript or PDF. The reviewed second edition supplied the scientific evidence for Stage 10.5.

- Comprehensive English LaTeX research report for LogXY and Davide.
- Flexible target of approximately 80–120 pages.
- Cover the entire internship research.
- Include comprehensive literature, datasets, methodology, architectures, experiments, results, limitations, negative findings and final pipeline selection.
- Include mathematical formulations, algorithms, tables, charts and technical diagrams.
- Include appendices and complete bibliography.
- Produce compiled PDF and editable LaTeX sources.

### 10.5 Official PoliTO Internship Report

Completed on 2026-12-15 for private student review. [Validation notes](../../reports/internship/README.md) cover the independent build and benchmark checks. No portal submission or certification of hours.

- Professional English LaTeX internship report.
- Flexible target of approximately 20–30 pages or longer where justified.
- Do not impose an arbitrary maximum length.
- Verify current PoliTO and academic tutor requirements before finalizing.
- Include company introduction, internship objectives, research background, methodology, experiments, results, acquired skills, final architecture and conclusions.
- Derive the report from the comprehensive technical research report without unnecessary duplication.
- Produce compiled PDF and editable LaTeX sources.

### 10.6 Executive Summary

Completed for private review on 2026-12-17. See the [validation record](../../reports/executive/README.md). Stage 10.7 requires explicit researcher approval.

- Professional 5–8-page report for LogXY management and supervisors.
- Research objectives.
- Principal results.
- Final architecture.
- Technical contributions.
- Scientific limitations.
- Practical recommendations.

### 10.7 Scientific and Technical Report Review

Completed on 2026-12-17. See the [review record](../../reports/review/README.md), [cross-document checks](../../reports/review/cross_document_checks.csv) and [audit summary](../../reports/review/review_audit_summary.json). Stage 10.8 awaits explicit researcher approval.

- Verify all metrics, citations, equations and references.
- Verify all tables, charts and diagrams.
- Verify scientific claims against source evidence.
- Validate LaTeX compilation.
- Resolve missing references and cross-references.
- Review typography, layout and academic English.
- Clearly separate real-data and synthetic findings.

### 10.8 Final Presentation and Speech

Completed on 2026-12-17 for private review (speaker notes omitted per researcher instruction). See the [presentation record](../../reports/presentation/README.md) and [presentation metadata](../../reports/presentation/presentation_summary.json). Stage 10.9 awaits explicit researcher approval.

- Comprehensive final research presentation for Davide.
- Research objectives and methodology.
- Principal successful experiments.
- Unsuccessful approaches.
- Final benchmark comparisons.
- Selected models and pipelines.
- Scientific limitations.
- Final system architecture.
- English speaker notes for every slide.

### 10.9 Final GitHub Repository Cleanup

Completed on 2026-12-17. Updated [README.md](../../README.md), [docs/REPOSITORY_MAP.md](../REPOSITORY_MAP.md), [docs/CHECKPOINTS.md](../CHECKPOINTS.md), [docs/CLEANUP_CANDIDATES.md](../CLEANUP_CANDIDATES.md), and [docs/GITHUB_RELEASE_CHECKLIST.md](../GITHUB_RELEASE_CHECKLIST.md); added `/presentation_output/` to `.gitignore`; removed 21 gitignored regenerable `.chart-data-*` scratch directories while preserving all historical evidence; and expanded `.github/workflows/ci.yml` with `tests/test_scientific_review.py` (`test_repository_cleanup_hygiene`). Stage 10.10 awaits explicit researcher approval.

- Organize existing repository.
- Update README and technical documentation.
- Provide checkpoint and dataset inventories.
- Provide reproducibility and environment instructions.
- Preserve historical research.
- Remove unnecessary duplication only when proven safe.
- Run final regression tests and GitHub Actions CI.

### 10.10 Final W&B and Benchmark Delivery

Completed on 2026-12-17. Reconciled all `367` live W&B runs (`346` finished, `14` failed, `4` killed, `3` crashed; `34` failed/crashed/killed/interrupted rows preserved verbatim), verified the unchanged `116`-sheet workbook (`0` cached formula errors, `11` PNG/`11` SVG charts), and consolidated `49` unresolved historical discrepancies/gaps/literature leads under [`reports/wandb_delivery/`](../../reports/wandb_delivery/README.md).

- Final W&B dashboard and verified evidence tables.
- Final benchmark workbook.
- Structured CSV and JSON exports.
- Scientific visualizations.
- Preserve failed and interrupted runs for provenance.
- Document unresolved historical evidence.

### 10.11 Claude Code Skill and Research Continuation

Completed on 2026-12-17. Updated [`.claude/skills/logxy-cluster/SKILL.md`](../../.claude/skills/logxy-cluster/SKILL.md) and [`architecture-selection.md`](../../.claude/skills/logxy-cluster/references/architecture-selection.md) with Stage 9 selected pipelines, Phase 16C.7/MR-25/MR-28 alignment, and retired-method guardrails, and created [`research-continuation.md`](../../.claude/skills/logxy-cluster/references/research-continuation.md).

- Project-specific Claude Code Skill.
- Repository architecture.
- Research history.
- Selected model and pipeline descriptions.
- Dataset and checkpoint requirements.
- Benchmark protocols.
- Reproducibility instructions.
- Known limitations.
- Research continuation documentation.

### 10.12 Final Project Delivery and Internship Completion

Packaged and verified locally outside Git on 2026-12-17 (`LogXY_Final_Handover_2026-12-17/` and `LogXY_Final_Handover_2026-12-17.zip`, status `packaged_held_not_delivered` in [`reports/delivery/README.md`](../../reports/delivery/README.md)); **held pending explicit researcher authorization to deliver/submit** (speaker notes omitted per researcher instruction; no GitHub release created).

The handover package includes the following deliverables.

- Official PoliTO Internship Report PDF.
- Final Technical Research Report PDF.
- Executive Summary PDF.
- Final presentation and speaker notes.
- Final benchmark workbook.
- Structured benchmark exports.
- Scientific visualizations.
- GitHub repository.
- Claude Code Skill.
- W&B dashboard.
- Complete LaTeX sources.
- Verified shared bibliography.
- Reproducibility documentation.

The Interactive Forest SAR Simulator is an optional post-internship portfolio extension outside required deliverables. Academic paper preparation and submission are explicitly outside the current project scope.

## 3. Master Ordered Research Roadmap (Historical priorities and final stages)

Full per-item specifications (15 fields each) live in [`docs/benchmarks/master_research_roadmap_2026-12-10.csv`](../benchmarks/master_research_roadmap_2026-12-10.csv).

| Priority | ID | Workstream / Work Item | Current Status | Hardware | Primary Gate / Stop Condition |
|---:|---|---|---|---|---|
| **0** | `MR-00` | Claude Code skill (`logxy-cluster`), HPC templates, full-dataset tooling, checkpoint transfer inventory & CI | **COMPLETED** (extended in this milestone) | Local CPU/GitHub | Verify all docs/scripts/CI green; real NVIDIA CUDA & Claude CLI runtime unverified locally |
| **1A** | `MR-01` | MALA technical feasibility audit & general-purpose HPO design | **COMPLETED** (read-only audit) | None (audit) | Direct MALA CV reuse rejected (DFT-coupled); native Optuna + deterministic grid adopted; separate conditional MALA track reserved for Davide's weekend cases |
| **1B** | `MR-02` | Phase 16C.7 `DinoUNetInspired` thermal pseudo-mask calibration-only inference HPO | **COMPLETED (VAL600 FP 2.77 → 0.3067, 0 LOST TPs; W&B `2nh0877g`)** | Local M4 MPS (~58 s) | Zero retraining; `test1376` untouched; passes aggregate `<=0.425` (`0.3067`, misses `0.30` by `0.0067`), but `seq 052` still `0.695` FP/img + historical `cal100`/`val600` exposure; multi-sequence calibration (`MR-10`) required before `test1376` |
| **2A** | `MR-03` | WiSARD official `971.6 MB` single-flight sample audit (Stage W0) & full `40.54 GB` `WiSARDv1` acquisition/split protocol | **STAGE W0 COMPLETED (W&B `3wt0ga3q`); FULL 40.54 GB CLUSTER-GATED** | Local CPU (direct ZIP) / Cluster (`≥110 GiB`) | Stage W0 (`264` VIS `3840×2160` + `264` IR `640×512`, `0` malformed/EXIF/YAML/calib): caught 0-based VIS vs. 1-based IR (`lag=-1`); raw med IoU `0.0000` (`78.1%` zero, `22.1 IR px` shift, `1.50×W/1.10×H` FoV ratio); proved `~0.45`-frame motion sync jitter (`r=0.9252`, `med cos=-0.996`); `0/6` label-free methods passed `8px/16px` gate (`multiscale NMI+Edge 3.76px med / 0.558 IoU`, failed `p95=34.5px`). `rgb_thermal_feasibility=verified_paired_unregistered` → pixel/feature fusion BLOCKED; full `WiSARDv1` awaits `≥110 GiB` cluster storage & license verification |
| **2B** | `MR-04` | Comprehensive Oliver Bimber portfolio screening (205 unique records; 27/27 mandatory papers) & AOS Zenodo/JKU-ICG geometry audit | **COMPLETED (205 SCREENED; PARTIAL BLOCKER RELIEF)** | None (audit) | Preserves local `4024677`+`6382373`; Flight `F0` DEM/`LFR_SIMPLE` + `YOLO.zip` single-image thermal labels discovered; 17 flights still lack DEM/virtual-cam/3D contours |
| **2C / 4** | `MR-18` | AOS Optical/Geometric Image-Formation Sensitivity (18A), Automatic Visibility Optimization (18B), & Camera Pose Error Reduction (18C: Kurmi et al. 2021) | **STAGES 18A, 18B & 18C COMPLETED (W&B `2kqnb1f6`, `cyd8akux`, `sgaazjj6`)** | Local M4 MPS/CPU (7m + 20m + 36m/8m) | Stage 18A (`574` `TRAIN+VALID` imgs): `conAHE` boosted `DinoUNet` `2.90×` while hurting MVR/YOLO; `fpH` hurt MVR on `6/6` scenes. Stage 18B (`TEST` & `F0` excluded): GLV doubled MVR LOSO `AP`. Stage 18C (`344` synthetic runs + `40` real vps × `22` controlled `R`/`N` arms, SAR `IoU25/50/75` protocol): synthetic Kurmi 3-DoF cut `trans_high` error `-76.7%/-61.9%` (`D=0/0.40`, `+8.5–15.4 dB` PSNR) while verifying planar `(dt_xy ↔ dr_xy)` degeneracy & high-occlusion degradation (`D=0.65–0.80`). Real AOS: pose correction sharpened all arms (`GLV +5.2–7.8%`, Tenengrad `+65–78%`, `0.39–2.53 s/vp`), unlocked wide-aperture **`P_glv_N96_R55_mm`** as #1 LOSO `FROC25@0.425` for all 3 DINOv3 models (**`DinoUNet 0.913` / `VALID/O6 0.955`**, `Frozen 0.253`, `LoRA 0.241` + `#1 FROC50 0.171`), and rescued `YOLO11s` `5–12×` (`LOSO AP50 0.020→0.221`). Negative: `0.8–2.0 px` centroid drift hurt strict `AP50/AP75` on `DinoUNet`/MVR; naive cross-vp reuse failed (`+0.1%` GLV gauge mismatch) |
| **3A** | `MR-05` | WiSARD locked RGB & thermal zero-shot cross-dataset benchmark | **PLANNED (DATA-GATED)** | Single CUDA GPU | Acquire & audit flight-disjoint `WiSARDv1`; evaluate source-locked checkpoints without target tuning; no fabricated visibility labels |
| **3B** | `MR-06` | WiSARD target calibration, bounded inference HPO (Optuna/Grid) & progressive fine-tuning (Frozen → LoRA → Dino U-Net → YOLO11s → mixed replay) | **PLANNED (DATA-GATED)** | External CUDA GPU(s) | Strict flight-disjoint calibration/val/test; always report source retention on ForestPersons/ForestPersonsIR |
| **4A** | `MR-07` | **Multi-Modal RGB–Thermal Fusion** on verified local AOS paired datasets (`Zenodo 6382373` `432` Slice A integrals + `Zenodo 4024677` `40` rigid-rig raw vps; `8` fixed ckpts, `7` pairs × `14` methods + Method H) | **COMPLETED (2026-12-13, W&B `tirxjvx6`, 71-sheet workbook)** | Local M4 MPS (`6m 44s`) | Heterogeneous `RGB LoRA + DinoUNet Pseudo` w/ `E_wbf_align_tol` surged `AP50` **`+23.1 pp` Integral (`0.319→0.550`, `FROC50 3.28×`)** & **`+16.7 pp` Raw (`0.330→0.497`, `FROC50 1.86×`)** (`642:8` & `49:0` IoU wins); Raw `FROC25` `+1.04 pp` (`0.865→0.875`), Integral `LOSO R25` `+2.3–3.5 pp` (pooled Integral `FROC25` thermal still led `0.840` vs `0.810`); `H1/H2` rejected (`-53.7/-10.9 pp`, `6.3–7.4` empty FP); `MR-28` Pipelines 1–3 prepared |
| **4A-2** | `MR-27A` | **Official AOS Dataset Comprehensive Audit** (all `13` official `JKU-ICG/AOS` resources, local `4024677`/`6382373` rigid-rig verification, `6`-VP detector sanity check, `MR-07`/`MR-28` protocol) | **COMPLETED (2026-12-13, W&B `230htgy0`, 69-sheet workbook)** | Local M4 MPS (`50.5 s`) | Zero large downloads; zero retraining; protected `TEST` hard-blocked; verified `3,089` calibrated RGB↔T pairs (`0.000 m`, `0.8896°`, `2.8–4.1 px` residual after $H$) & `4,266` exact paired integrals; proved integral RGB lifts RGB DINOv3 candidate ceiling `4.6–4.7×` (`0.146→0.667`); confirmed no RGB `DinoUNetInspired` ckpt exists |
| **4A-3** | `MR-28` | **Simultaneous Multi-View + Multi-Modal Fusion** (Pipelines `1, 2a, 2b, 3` on already-local `Zenodo 4024677` `564` calibrated RGB+T views / `40` ref vps / `192` GTs, bit-exact MR-25 reproduction, view-count & policy sweeps, alignment & `2×2` SAHI) | **COMPLETED (2026-12-13, W&B `pjtfkxn9`, 73-sheet workbook)** | Local M4 MPS (`2m 16s` cached) | Bit-exact MR-25 reproduced (`0.9750 / 0.3333 / 0.9948 / 0.000 empFP`); **`P2b (F_rescue/E_wbf)` strictly dominated MR-25** (`LOSO R25 0.9883`, `FP25 0.333`, `FROC25 0.9948`, `AP50 0.556–0.585`, `FROC50 0.287–0.365`, `empFP 0.000`); **`P1a` surged `AP50 0.314→0.908` / `FROC50 0.089→0.854` (`9.65×`)** at `0.000` empFP (`LOSO R25 0.954`); `P3` (`0.702`) & `strict_and` (`0.204`) trailed; `2×2` SAHI stays high-altitude trigger |
| **4A-4** | `MR-29` | **Multi-View + Multi-Modal RGB–Thermal Simulation** (`102` paired volumetric RGB+T scenes / `1,632` views, 33k GDrive audit, `7` ckpts, Systems `A–H`, occlusion/100–200 trees/ha/alt/FoV/temp/camo/rocks/geom/SAHI/visibility/moving) | **COMPLETED (2026-12-13, W&B `r8w4sb31`, 75-sheet workbook)** | Local M4 MPS (`~10m` cold / `2m` cached) | Verified 33k GDrive is THERMAL-ONLY (not downloaded); `7/7` ckpts passed synthetic compatibility; pooled `20–85%` occ: `F` (`FROC25 0.533 [+8.9pp]`, `FP25 0.000`, warm-rock empFP halved `1.333→0.667`), `G` (`AP25 0.564`, only rescue in `310 K` hot thermal `0.711 AP25`), `H` (`AP50 0.417 [7.7×]`, `FROC50 0.400 [6.0×]`); `2×2` SAHI rescued `50/70 m` & `75°` (`FROC25 0.000→0.667`, `F+SAHI` `0.000 FP`); `1.2 m/s` motion collapsed static AOS (`0.000`) → motivates `MR-30` |
| **4A-5** | `MR-30` | **AOS Drone Swarm Simulation** ([official source](https://doi.org/10.5281/zenodo.7472380), supervised synthetic evaluation) | **COMPLETED** | Local M4 MPS | Moving thermal MV at 1.2 m/s across six paired scenes improved from 3/18 to 13/18 detections at locked IoU25. FP/image changed from 3.500 to 0.000 and FROC25 at 0.425 from 0.056 to 0.778. 77-sheet workbook. W&B `zqkt5yzp`. |
| **4A-6** | `MR-27B` | **AOS Camera Compatibility & Geometric Robustness** | **COMPLETED** | Local M4 MPS and CPU | L-BLAST and MAP2 specification review, O6 validation, matched simulation, registration and sparse plane study. 81-sheet workbook. W&B `05035byl`. Final consolidation unstarted. |
| **4B** | `MR-08` | AOS published YOLOv3-SPP audit (`YOLO.zip`) & matched single vs. integral thermal benchmark (`SARAOS/img` vs `SARAOS/AOS`, `TRAIN+VALID`) + conditional 17-flight raw-RGB multi-view | **STAGE 1 COMPLETED (W&B `ok4uq5oa`); 17-FLIGHT RAW-RGB GATED** | Local M4 MPS (8m22s) | `YOLO.zip` (`7.96 GB`, MD5 verified) audited directly; `TEST` strictly locked (published YOLOv3-SPP JSONs `TEST`-only at `IoU=0.25`); raw `img` vs `AOS` unaligned (`med IoU 0.037–0.167`), label-free FFT PCC aligned `80` `TRAIN+VALID` pairs (`med IoU 0.757–0.920`); `A_single` beat `B_integral` on `Frozen/LoRA/YOLO` (`O1–O6` open winter canopy), `DinoUNet` preferred `B_integral`; 17-flight raw-RGB stays gated on JKU-ICG metadata |
| **4C** | `MR-17` | **Highest New AOS Priority:** Single + Integral Fusion (`10.3390/rs16040673`, Zenodo `10450971` MIT `Code.zip`) for DINOv3/Dino U-Net/YOLO | **STAGE 1 THERMAL COMPLETED (W&B `ok4uq5oa`); 3-CH RGB+IR GATED ON WISARD/F0** | Local M4 MPS (8m22s) | Official 3-ch demos reproduced (`SSIM 0.93–0.99`, `197.4 ms` MPS / `483.7 ms` CPU). Adapted thermal Bimber fusion (`72.6 ms`) beat `B_integral` & naive `C_simple` on `Frozen` (`AP 0.1167→0.2102`, `+61` TPs), `LoRA` (`0.1498→0.2493`, `+95` TPs), and `YOLO11s` (`0→158` TPs), but `LoRA A_single` still beat `D_bimber` on `AP75` (`0.1039` vs `0.0929`), `FROC50@0.425` (`0.4057` vs `0.2273`), and LOSO calibration; `DinoUNet` degraded (`-18` TPs) |
| **4D** | `MR-19` | Vision-Reasoning-Guided Occlusion Removal (`arXiv:2606.19985`) safety & detection pilot | **CONDITIONALLY GATED** | External CUDA GPU (≥24 GB) | Blocked until public code/weights/license verified; must audit hallucinated-person FPs on empty-forest negative controls |
| **5A** | `MR-20` | Motion-Aware Temporal Detection & Tracking (`MR-20A` `IAOS` Zenodo `6966437` **COMPLETED**; `Through-Foliage Tracking` Zenodo `5680949` & `trACT` still planned/data-gated) | **`MR-20A` COMPLETED (W&B `n14ym0om`); `MR-20B/C` PLANNED** | Local M4 MPS (done) / Single GPU | `MR-20A` verified Zenodo `6966437` (`0` box GT; lex-sort bug found; Fig5 CNR `5.91→8.36` / `2.63→5.87`), proved IAOS+Radon `W=32` boosts occluded synthetic moving `FROC25` (`LoRA 0.000→0.667 @ 0 FP`, `Box 0.611`, `Frozen 0.556`, `Pseudo/ArmC 0.500`; blind `LoRA 0.444`) while destroying stationary people (`stat_R25=0.000`), and showed MR-25 temporal fusion `E` rescues `YOLO11s` (`0.9` real Fig5 ROI hit, `0.0` off-ROI); `MR-19` rechecked & still `CONDITIONALLY_BLOCKED_NO_PUBLIC_CODE` |
| **5B** | `MR-21` | Synthetic Aperture Anomaly Imaging (`Zenodo 7867080` SAAI **COMPLETED 2026-12-12**, W&B `jxg2kvgq`; Weitefeld `Zenodo 15848419` deferred) | **COMPLETED (SAAI PILOT; WEITEFELD DEFERRED)** | Local M4 MPS | Exact MR-25 (`DinoUNet Pseudo` `0.9750 LOSO R25 / 0.9948 FROC25 / 0.000 empFP`) unchallenged (+0.0000 from SAAI rerank/rescue); continuous thermal SAAI `D` reached `0.7780` zero-shot (beating binary `C` `0.4510` & `A/B` `0.0000`); Approach 8 selective `3×3 top-4` SAHI cut POP latency `42.8%` while beating `Full_3x3` FROC25 (`0.3579` vs `0.2970`); RGB RX fired on `97.2%` of `ForestBelongings` clothes & raised YOLO belonging FPs `+41%` |
| **5C** | `MR-22` | Controlled AOS Simulation, Occlusion Limits & Search-Coverage Uncertainty (`bostelma/gazebo_sim`, `tensorware/aos-simulation`, `DeepForest`, `arXiv:2611.04548`) **COMPLETED 2026-12-12** (W&B `9t8ss48p`) | **COMPLETED (BOUNDED PILOT; CLUSTER GAZEBO CONFIG READY)** | Local M4 MPS / Linux CUDA | Verified `arXiv:2611.04548` has no public code/weights & `gazebo_sim` needs Ubuntu 22.04+Apptainer (`configs/hpc/mr22_gazebo_sim_cluster.sh`); Exact MR-25 leads static occlusion to `85–95%` (`83–100%` misses in oracle blind spots); `2×2` SAHI rescues `70 m` (`0→0.444`) & `75°` FoV (`0→0.778`) scale collapse; passive `U_dep` works at `20–40%` (`AUROC 0.88–0.96`) but fails at `≥75%` closed canopy; deployable `D_geom_coverage` tracks Oracle within `0.4 pp` |
| **6A** | `MR-09` | External cluster intake & full-dataset ForestPersons RGB training (Frozen MVR, LoRA MVR, YOLO11s, Dino U-Net RGB) | **ARCHIVED — OUTSIDE ACTIVE SCOPE (CONFIGS PRESERVED)** | External CUDA GPU(s) (archived) | Archived per supervisor direction (2026-12-13); all manifests, scripts, and `configs/hpc/*` templates remain preserved verbatim for external reproduction |
| **6B** | `MR-10` | External cluster full-dataset ForestPersonsIR thermal training (Frozen MVR, LoRA MVR, YOLO11s, Dino U-Net box & thermal pseudo-mask) | **ARCHIVED — OUTSIDE ACTIVE SCOPE (CONFIGS PRESERVED)** | External CUDA GPU(s) (archived) | Archived per supervisor direction (2026-12-13); all manifests, scripts, and `configs/hpc/*` templates remain preserved verbatim |
| **6C** | `MR-11` | Interrupted `clean-B400 LoRA` completion (resume epoch 6/20 or clean restart) + parallel fine-tuning HPO (Optuna/Sobol job array) | **ARCHIVED — OUTSIDE ACTIVE SCOPE (CONFIGS PRESERVED)** | External CUDA GPU (archived) | Archived per supervisor direction (2026-12-13); resume checkpoint `4787ce97...` and inventory preserved |
| **6D** | `MR-23` | **Joint FCOS Detection and Dino U-Net Segmentation with Thermal Pseudo-Mask Supervision** (controlled 4-arm thermal pilot → conditional RGB & full-dataset CUDA extension) | **THERMAL PILOT COMPLETED (W&B `etloizsy`; CONDITIONAL GATE NOT MET FOR JOINT REPLACEMENT)** | Local M4 MPS (`29m`, done) / External CUDA GPUs (conditional two-stage follow-up only) | Standalone `Arm C` (`R50 0.9600@FP 0.270`, `AP 0.6866`, `AP75 0.8278`, `FROC25/50@0.425 0.995/0.968`) beat all joint `Arm D` modes (`seg_only` hurt by gradient interference `AP 0.6017`, `FP 0.868`; `det_level_fusion` `FP 2.35–2.55`); aux seg boosted `fcos_only` (`AP 0.206→0.307`, `FROC50 0.512→0.658`); `test1376` strictly locked; do not replace `Arm C` with single-stage joint RGB/CUDA |
| **6E** | `MR-24` | **Historical Search-and-Rescue (SAR) Benchmark Re-evaluation** (saved-prediction IoU25/50/75 audit, localization error taxonomy & 10k/2k paired bootstrap across 49 non-TEST runs) | **COMPLETED (W&B `qh93g40r`; 49/49 REPRO OK; ZERO TRAINING/INFERENCE)** | Local CPU (`139.9 s`, done) | RGB `holdout1200` `YOLO−Frozen` gap drops `93.5%` (`AP75 +35.06 pp → AP25 +2.29 pp [-0.25,+5.04]`, `FROC25@0.425 +2.26 pp [-0.82,+5.33]`), while YOLO stays #1 in `vis=20%` (`85.3% vs 72.1%`) & `Clean-B400`; `99.7%` of RGB GTs have saved DINOv3 `IoU≥0.25` candidates (`+90` recovered at op, `58.9%` undersized); IR `Frozen t1000` (`100% FROC25`) & `DinoUNet Box 16C.7` (`99.83%@0.207 FP, 24ms`) lead in-domain; `DinoUNet Pseudo 16C.7` dominates cross-domain AOS (`AP25 0.8535 / R25 94.4% / +877 ppl`); protected `TEST` untouched |
| **6F** | `MR-25` | **Geometric Multi-View Person Detection and Detection-Level Fusion** (bounded extension of `MR-08`/`MR-17`/`MR-18` on local AOS `TRAIN+VALID`, Methods `A–G`, `N∈{4,8,16,32}`, `R∈{2.0,3.5,5.5}`, 6 fixed thermal models) | **COMPLETED (W&B `2buwj9cj`; 6/6 MODELS GAIN OVER A & INTEGRAL B/C; ZERO RETRAINING)** | Local M4 MPS (`414 s` cached, done) / Single CUDA GPU | `6-fold LOSO R25` improved across all `6/6` detectors: `DinoUNet Pseudo 16C.7` `0.8352(A)/0.8862(C2)→0.9750` (`FP25 0.333`, pooled `FROC25@0.425 0.9948` [`191/192`], `0.0` empty FP w/ `E_proj_wbf_N16_R55`, `420 ms/vp` `1.87×` faster than `C2`); `MR-23 Arm C` `→0.9633` (`O6 0.9091`); `YOLO11s` rescued from integral blur (`0.2176 A / 0.0660 C1 → 0.4267`, `112 ms`); negative: MR-18C GLV pose corr hurt `16/18` pairs (`+0.4–0.8 px`), `D_proj_nms` exploded FP (`72.4`), `corners` proj boosted tight-mask `AP50` `+10.9–16.0 pp`; protected `TEST` untouched; 17-flight raw-RGB stays gated in `MR-08` |
| **7** | `MR-12` | Retained original architecture baselines (DEIMv2-L DINOv3 ViT-S, RT-DETR-L 2-seed replication, D-FINE-S, Thermal YOLO `train3000`, DETR-R50 / DCN Faster R-CNN, RF-DETR-S, NOMAD) | **DEFERRED BEHIND P1–P6 (INCLUDING `MR-23`)** | External CUDA GPU(s) | Lower priority than supervisor-requested HPO, WiSARD, AOS, full-dataset core models, and `MR-23` joint FCOS + Dino U-Net study; license/quota gates remain enforced |
| **8A** | `MR-13` | Final Comprehensive Benchmark Consolidation and Scientific Evidence Audit | **COMPLETED** (2026-12-13) | Local CPU | 215 registry entries, 7,133 source records, 365 historical runs. Selection is recorded separately in stage 9. |
| **8B** | `MR-14` | Phase 18 — Optimization & Deployment (CUDA/edge profiling, FP16/BF16, INT8 quantization, distillation/pruning, ONNX/TensorRT, Jetson) | **ARCHIVED — OUTSIDE ACTIVE SCOPE (PER SUPERVISOR DIRECTION)** | External CUDA / Edge (archived) | Archived per supervisor direction (2026-12-13); memory optimization, quantization, latency optimization, and edge deployment are no longer active scope |
| **9** | Selection | Final Model & Pipeline Selection | **COMPLETED** | Local CPU | 18 original candidates, 30 profiles, 11 verified checkpoint hashes |
| **10** | `MR-15` | Final Deliverables & Project Handover (reproducible repo, final checkpoint inventory, technical report, cumulative W&B workbook, slides, supervisor handover) | **10.10–10.11 COMPLETE · 10.12 PACKAGED & HELD (AWAITING DELIVERY)** | Local | Full auditability, verified W&B dashboards, clean GitHub history |
| **Cond.** | `MR-16` | Conditional MALA / Weekend Large-Scale Test Cases (*"hige case"*) | **ON HOLD (AWAITING SUPERVISOR INPUT)** | TBD | Keep isolated from CV pipeline until Davide specifies exact files, domain, and objective |

---

## 4. Completed Local Milestones (`MR-02`, `MR-18 Stages 18A & 18B`, `MR-08/MR-17 Stage 1`, `MR-03 Stage W0`) & Next Bounded Actions

- **Phase 16C.7 (`MR-02`) Completed (2026-12-11, W&B [`2nh0877g`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2nh0877g)):** [`docs/reports/phase16c7_dino_unet_calibration_2026-12-11.md`](../reports/phase16c7_dino_unet_calibration_2026-12-11.md). Cut `thermal_pseudo_mask` `val600` FP/image `2.7700 → 0.3067` (`-88.93%`) with `0` lost TPs (`Recall 0.9550`, `AP75 0.7938`, `24.1 ms/img`); protected `test1376` untouched.
- **MR-18 Stage 18A Completed (2026-12-11, W&B [`2kqnb1f6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2kqnb1f6)):** [`docs/reports/mr18a_aos_image_formation_sensitivity_2026-12-11.md`](../reports/mr18a_aos_image_formation_sensitivity_2026-12-11.md). Evaluated all 4 source-locked thermal detectors on `574` `Zenodo 6382373` `TRAIN+VALID` images (`TEST` untouched): `LoRA MVR` led Slice A ranked `AP` (`0.0710`), `DinoUNet (16C.7)` led `AP50`/`Recall` (`0.2952 / 0.5573`, `0/1264` TPs suppressed at `min_area=64`, `25.5 ms/img`), and `YOLO11s` collapsed zero-shot (`AP 0.0001`). `conAHE` had strong model-opposite effects (`DinoUNet AP 2.90×`, `+3.78` empty FP; `MVR AP` negative; `YOLO FP 14.7×`), and `fpH` defocus degraded Full-MVR on `6/6` scenes.
- **MR-08 / MR-17 Stage 1 Completed (2026-12-11, W&B [`ok4uq5oa`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ok4uq5oa)):** [`docs/reports/mr08_mr17_aos_single_integral_fusion_2026-12-11.md`](../reports/mr08_mr17_aos_single_integral_fusion_2026-12-11.md). Verified `YOLO.zip` (`7.96 GB`), `Code.zip` (`18.84 MB`), and `Data.zip` (`7.87 MB`), reproduced Youssef & Bimber (2024) 3-channel demos (`SSIM 0.93–0.99`, `197.4 ms` MPS / `483.7 ms` CPU), proved raw `SARAOS/img` vs. `SARAOS/AOS` are unaligned (`med IoU 0.037–0.167`), and aligned `80` `TRAIN+VALID` pairs (`60` pos `O1–O6` + `20` empty `F8`/`F10`; `TEST` strictly untouched) via label-free FFT PCC (`med IoU 0.757–0.920`). Adapted thermal Bimber fusion (`72.6 ms/img`) beat `B_integral` and naive `C_simple` on `Frozen` (`AP 0.1167→0.2102`, `AP75 1.94×`, `+61` net TPs), `LoRA` (`0.1498→0.2493`, `AP75 1.90×`, `+95` net TPs), and `YOLO11s` (`0→158` TPs, `6/6+`), **but** on `LoRA` (strongest model) `A_single` still led `AP75` (`0.1039` vs. `0.0929`), `FROC50@0.425` (`0.4057` vs. `0.2273`), and 6-fold LOSO (`R 0.300@FP 0.433` vs. `0.197@FP 0.450`), and `DinoUNet` preferred pure `B_integral` (`AP 0.0503` vs. `0.0382`, `-18` net TPs, `0/6` LOSO folds).
- **MR-03 Stage W0 Completed (2026-12-11, W&B [`3wt0ga3q`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/3wt0ga3q)):** [`docs/reports/mr03_wisard_stage_w0_sample_audit_2026-12-11.md`](../reports/mr03_wisard_stage_w0_sample_audit_2026-12-11.md). Audited official `971.6 MiB` `WiSARD_Multi_Modal_Sample.zip` (`210417_MtErie_Enterprise`, direct ZIP read, zero training): `264` VIS `3840×2160` (`1,022` boxes, `100%` small if resized to `640w`) + `264` IR `640×512` (`1,006` boxes, `98.8%` COCO-small, `100%` white-hot `R==G==B`), `0` malformed/EXIF/YAML/calib/license, adjacent `dHash med 1.0/64` (mandating flight-disjoint splits). Caught 0-based VIS vs. 1-based IR (`lag=-1`, `3/3` empty matches), measured raw `med IoU = 0.0000` (`78.1%` zero, `22.08 IR px` shift, `1.500×W / 1.100×H` FoV ratio), proved `~0.45`-frame motion sync jitter (`r=0.9252`, `med cos=-0.996`, oracle static-rig `p95=39.24 IR px`), and verified `0/6` label-free methods pass the `8px/16px` coordinate-fusion gate (`multiscale NMI+Edge` reached `3.76 px med / 0.558 IoU` but failed `p95=34.51 px`). Canonical `rgb_thermal_feasibility` verdict: `verified_paired_unregistered` (pixel/feature fusion **BLOCKED**; WiSARD does not provide AOS single+integral geometry).
- **MR-18 Stage 18B Completed (2026-12-11, W&B [`cyd8akux`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/cyd8akux)):** [`docs/reports/mr18b_aos_visibility_optimization_2026-12-11.md`](../reports/mr18b_aos_visibility_optimization_2026-12-11.md). Confirmed `JKU-ICG/AOS` `F0` demo corresponds to protected `TEST/F0` (strictly excluded all `TEST` scenes) and built a clean-room PyTorch planar AOS renderer + Kurmi et al. (2020) GLV optimizer (`src/forestpersons/aos_visibility.py`, avoiding Linux/non-commercial `LFR_SIMPLE`). Synthetic 3D occluded light fields (`D = 0..0.80`) verified GLV recovers tilted ground planes at `80%` occlusion (`|Δd|=0.08`, `|Δtx|=0.19°`) while Laplacian fails (`12°` error). On `40` real `TRAIN+VALID` calibrated viewpoints (`192` GT people, verified `0.00 px` / `NCC 0.9994–0.9999` label identity), GLV optimization doubled DINOv3 Full-MVR 6-fold LOSO `AP` over fixed integration (`Frozen 0.051→0.100`, `AP75 2.57×`, `FROC50 6.5×`; `LoRA 0.063→0.132`, `AP75 2.89×`, `FROC50 8.5×`), and calibration-selected `B2 (GLV N=32)` reached `0.122/0.142` beating single-view `R0`. Conversely, pure `minmax` GLV hurt `DinoUNetInspired` (`0.090→0.063`, `r=-0.25`) until paired with `p1_p99` contrast (`B4`, LOSO `AP 0.129`, `R 0.651`), `YOLO11s` remained collapsed (`AP 0.001–0.005`), and GLV optimization cost `~20.3 s/vp`.
- **MR-18 Stage 18C Completed (2026-12-11, W&B [`sgaazjj6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/sgaazjj6)):** [`docs/reports/mr18c_aos_pose_correction_2026-12-11.md`](../reports/mr18c_aos_pose_correction_2026-12-11.md). Implemented Kurmi, Schedl & Bimber (2021, `10.1109/LGRS.2021.3051718`) sequential GLV-sorted Nelder-Mead pose error reduction (`src/forestpersons/aos_pose_correction.py`, anchor camera frozen) and extended `src/forestpersons/evaluation.py` with the SAR protocol (`AP25/50/75`, independent `Recall/FP@IoU25/50/75`, `FROC@IoU25/50` at `0.15–0.425` FP/img, center error, pred/GT area ratio). Synthetic (`344` runs, `D=0..0.80`): exact Kurmi 3-DoF reduced `trans_high` error `-76.7%` (`D=0`) and `-61.9%` (`D=0.40`, `+8.5–15.4 dB` PSNR), verified planar `(dt_xy ↔ dr_xy)` focus-equivalence (`rot_high` `+17.85 dB` PSNR), and exposed high-occlusion failure (`D=0.65–0.80` `<15%` pose reduction despite `+77–200%` GLV). Real `TRAIN+VALID` (`40` vps × `22` controlled `R`/`N` arms, `TEST` locked): pose correction sharpened every arm (`GLV +5.2–7.8%`, Tenengrad `+65–78%`, `0.39–2.53 s/vp`), unlocked wide-aperture **`P_glv_N96_R55_mm`** as #1 6-fold LOSO `FROC25@0.425` for all 3 DINOv3 models (**`DinoUNet 0.913` / `AP25 0.9225` / `VALID/O6 0.955`**, `Frozen 0.253`, `LoRA 0.241` + `#1 FROC50 0.171`), and rescued `YOLO11s` `5–12×` (`LOSO AP50 0.020→0.221`, `FROC25 0.008→0.174`). Negative: `0.8–2.0 px` centroid drift degraded strict `AP50/AP75` (`DinoUNet` sits at `area_ratio ≈ 0.52`), naive `vp0→vp1..4` reuse failed (`+0.1%` GLV gauge mismatch), and `DinoUNet` cross-scene threshold calibration remains open.
- **MR-23 Thermal Pilot Completed (2026-12-11, W&B [`etloizsy`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/etloizsy)):** [`docs/reports/mr23_joint_dino_unet_fcos_2026-12-11.md`](../reports/mr23_joint_dino_unet_fcos_2026-12-11.md). Controlled 4-arm thermal pilot (`train400/cal100/val600`, `256×320`, 10ep, `test1376` locked): standalone `Arm C` (`DinoUNet` + Otsu pseudo-mask, `R50 0.9600 @ FP50 0.270`, `AP 0.6866`, `AP75 0.8278`, `FROC25/50@0.425 0.9950/0.9683`, `23.1 ms/img`) dominated all single-stage joint `Arm D` variants (`seg_only` degraded by gradient interference; conditional RGB/CUDA replacement gate **not met**), while auxiliary segmentation supervision strongly boosted `fcos_only` (`AP 0.206→0.307`, `FROC50 0.512→0.658`).
- **MR-24 Historical SAR Re-evaluation Completed (2026-12-12, W&B [`qh93g40r`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/qh93g40r)):** [`docs/reports/mr24_historical_sar_reevaluation_2026-12-12.md`](../reports/mr24_historical_sar_reevaluation_2026-12-12.md). Saved-prediction SAR audit (`49/49` exact reproduction, zero retraining/inference, protected `TEST` untouched): showed RGB `holdout1200` `YOLO−Frozen` gap drops `93.5%` from `AP75 +35.06 pp` to `AP25 +2.29 pp [-0.25,+5.04]` (`FROC25@0.425 +2.26 pp`), proved DINOv3 misses are imperfect boxes & ranking (`99.7%` saved `IoU≥0.25` candidate coverage, `58.9%` of recovered boxes undersized), verified `YOLO11s` still leads heavy `vis=20%` RGB (`85.3% vs 72.1%`), and established full-dataset CUDA priorities (`YOLO11s` + `Frozen/DinoUNet` on RGB; `DinoUNetInspired` + `Frozen Full-MVR` + multi-dataset `YOLO11s` on thermal).
- **MR-25 Geometric Multi-View Detection-Level Fusion Completed (2026-12-12, W&B [`2buwj9cj`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2buwj9cj)):** [`docs/reports/mr25_geometric_multiview_detection_2026-12-12.md`](../reports/mr25_geometric_multiview_detection_2026-12-12.md). Bounded planar-SFP multi-view pilot (`40` calibrated `TRAIN+VALID` viewpoints, `192` reference-frame GTs, `1,594` cached source frames, zero retraining/downloads, protected `TEST` untouched): detection-level geometric fusion (`E_proj_wbf`, `F_cons`, `G_vis_geom`) outperformed both Single-view (`A`) and Image-level Integral (`B/C1/C2`) across all `6/6` fixed thermal detectors in strict `6-fold LOSO` (`DinoUNet Pseudo 16C.7 LOSO R25 0.8352/0.8862 → 0.9750 @ FP 0.333`, pooled `FROC25@0.425 0.9948`, `0.0` empty FP w/ `E_proj_wbf_N16_R55`; `MR-23 Arm C → 0.9633`; `YOLO11s` rescued from integral blur `0.0660 → 0.4267` at `112 ms`), while proving MR-18C GLV pose correction does not help geometric box association (`16/18` pairs worse) and wide baseline (`R=5.5`) beats redundant dense views (`N=32`).
- **MR-20A IAOS Moving-Person Pilot Completed (2026-12-12, W&B [`n14ym0om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/n14ym0om)):** [`docs/reports/mr20a_iaos_moving_person_2026-12-12.md`](../reports/mr20a_iaos_moving_person_2026-12-12.md). Audited Zenodo `6966437` `IAOS.zip` (`79.20 MB`, `6` thermal sequences / `166` frames, `0` verified box GT; caught official lex-before-natural sort bug on `Fig3/4`), reproduced ROI-DIRECT IAOS + Radon (`Fig5` CNR `5.91→8.36` & `2.63→5.87`; post-integral Radon `SSIM 0.84–0.93` at `12–19×` speedup), verified MR-19 (`arXiv:2606.19985`) still lacks public code/weights, and demonstrated on `8` sequence-disjoint synthetic sequences (`65–75%` occ) that IAOS+Radon `W=32` rescues moving people (`LoRA FROC25 0.000→0.667 @ 0.0 FP`, `DinoUNet Box 0.611`, `Frozen 0.556`, `Pseudo/ArmC 0.500`; blind `LoRA W16 0.444`) while collapsing stationary recall to `0.000` — confirming a parallel stationary-person pathway and regime-specific choice between image-level IAOS (`C/D`) and MR-25 temporal fusion (`E`).
- **MR-20B Through-Foliage Tracking Pilot Completed (2026-12-12, W&B [`ef2ldz30`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ef2ldz30)):** [`docs/reports/mr20b_through_foliage_tracking_2026-12-12.md`](../reports/mr20b_through_foliage_tracking_2026-12-12.md). Audited Zenodo `5680949` `data.zip` (`360.64 MB`, `20` synchronized 10-camera RGB snapshot sets / `220` PNGs; `0` videos, `0` calibration, `0` timestamps, `0` GT; no ForestPersons RGB Dino U-Net exists), verified AOS integral cuts pixel RX clutter `5.9×` (`12.10→2.05`) and boosts fixed verified RGB detectors (`Frozen/LoRA` sets w/ det `50%/55%→95%`, `YOLO11s` `90%→100%` & `3.6×` top conf; only `9–19%` RX overlap), and proved on a 10-camera 1D-array synthetic spatiotemporal suite (`4 cal → 4 eval`, strictly separating observed vs. Kalman-extrapolated metrics) that **`T5_mv_rescue_track`** (`1.40 ms/f`) beats both single-view tracking (`T3_single` `obs_R25 0.4861 / IDF1 0.6148`) and spatial-only `T0_mv_rescue` (`obs_R25 0.8935 / IDF1 0.0420 / IDSW 184`) with **`obs_R25 0.9120 @ FP 0.344`, `obs_IDF1 0.9121`, `obs_HOTA 0.8734`, `obs_MOTA 0.8241`, `IDSW 4`, `100%` reacquisition, and `0.972` stationary recall** (extrapolated `pred_R25 0.9583 / pred_IDF1 0.9380`), while unsupervised `RX+Kalman` failed FP budgets (`FP 1.05–4.26`, `16.3f` clutter persistence) and `T6` DINOv3 crop appearance (`+6.27 ms/f`) gave zero extra `IDSW` gain over `T5`.
- **MR-26 Small-Target Adaptive Post-Processing & HPO Completed (2026-12-12, W&B [`l84tk8om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/l84tk8om)):** [`docs/reports/mr26_small_target_adaptive_postproc_2026-12-12.md`](../reports/mr26_small_target_adaptive_postproc_2026-12-12.md). Controlled within-checkpoint ablation (`min_area ∈ {1..96}`) across `3` fixed checkpoints (`pseudo`, `box`, `mr23_arm_c`; zero retraining; protected `TEST` locked): proved `min_area=64` caused `100%` of the real `IAOS Fig 5` collapse (`pseudo 0.000→0.950` at `16`, `arm_c 0.650→0.000` at `64`, `box 0.800`), showed `47–67%` of `POP` small misses occur upstream (`missing_activation`/`low_mask_prob`) requiring SAHI/higher res, confirmed canonical `ForestPersonsIR` presets must be preserved and target calibration is needed cross-dataset (`POP`-calibrated `C_res_norm` transferred cleanly back to `IR`), and showed stationary-camera `Method G` inflated foliage clutter (`empty_FP 4.42→7.50`). *(Note: MR-26's Method F AOS comparison was superseded by MR-26B's exact MR-25 baseline reconciliation below.)*
- **MR-26B MR-25 Reconciliation & POP Segmentation SAHI Completed (2026-12-12, W&B [`pf4qou3f`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pf4qou3f)):** [`docs/reports/mr26b_mr25_reconciliation_and_pop_sahi_2026-12-12.md`](../reports/mr26b_mr25_reconciliation_and_pop_sahi_2026-12-12.md). Reproduced exact MR-25 bit-for-bit from live FP32 maps (`pseudo 0.9750 LOSO R25 / 0.3333 FP25 / 0.9948 FROC25 / 0.000 empty FP`; `arm_c 0.9633 / 0.9740`), decomposed MR-26's gap (`baseline_length_scale=1.5→0.65 +23.2 pp`, atomic sweep `+11.5 pp`, FP16→FP32 `-28.6%` FP25), and proved matched small-component rescue (`Arms B–E`) does **not** beat `A_exact_mr25` (confirming `A_exact_mr25` remains canonical). On `POP cal200→dev200`, `D_3x3_M2_prob_hann` (`222.7 ms`, Hann cut seams `~2×`) reduced `missing_activation` **`76–83%`** (`147→35`) and boosted `pseudo` `FROC25@0.425` **`3.26×` (`0.129→0.421`)**, `AP25` **`3.59×` (`0.130→0.466`)**, `70 m R25` **`0.000→0.325`**, and `small_R25` **`0.000→0.307` (`0.347` w/ Mode F)**; `2×2` tiling (`95–121 ms`, `1314 MiB`) doubled full-image `512×640` (`0.402` vs `0.201`), while `Box-WBF` (`M1`) gave tighter FP (`0.395–0.485`) and led `arm_c`/`box`.
- **Next External Cluster / Approval-Gated Actions (once cluster access or review approval is granted):**
  1. **Cluster Core Models (`MR-10` / `MR-09` / `MR-11`):** Run `/logxy-cluster audit`, execute full-dataset `ForestPersonsIR` multi-sequence calibration for `DinoUNetInspired` before locked `test1376`, full `ForestPersons` RGB training, and `clean-B400 LoRA` completion on ≥24 GB CUDA GPU.
  2. **Joint FCOS + Dino U-Net Multi-Task Study (`MR-23`, prioritized ahead of deferred alternative detectors `MR-12`):** Execute the controlled 4-arm `ForestPersonsIR` thermal pilot (`train400/cal100/val600`, frozen DINOv3, matched budgets/seeds), then conditionally extend to RGB and full-dataset CUDA training.
  3. **Full `WiSARDv1` (`MR-05` / `MR-06`):** On cluster storage (`≥110 GiB` free) after license verification, run flight-disjoint `50/15/15/20` (`train/cal/val/test_locked`) independent RGB & Thermal detection benchmarks (with SAHI tiling) rather than unregistered pixel/feature fusion.

---

## 5. `MR-23` Experimental Specification — Joint FCOS Detection and Dino U-Net Segmentation with Thermal Pseudo-Mask Supervision

- **Priority:** `6D` (strictly prioritized ahead of deferred alternative detector architectures in `MR-12`: DEIMv2-L, RT-DETR-L, D-FINE-S, DETR-R50, DCN Faster R-CNN, RF-DETR-S).
- **Status:** `THERMAL PILOT COMPLETED` (`2026-12-11`, W&B [`etloizsy`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/etloizsy), [`docs/reports/mr23_joint_dino_unet_fcos_2026-12-11.md`](../reports/mr23_joint_dino_unet_fcos_2026-12-11.md); `test1376` strictly locked). **Conditional RGB/CUDA replacement gate NOT met:** standalone `Arm C` (`R25 0.9867 @ FP25 0.2433`, `R50 0.9600 @ FP50 0.2700`, `AP 0.6866`, `AP75 0.8278`, `FROC25/50@0.425 0.9950/0.9683`, `23.10 ms/img`, `area50_vis20=0.964`) dominated all `Arm D` joint variants and all 5 inference modes, whereas auxiliary segmentation supervision gave a strong training-time boost to `fcos_only` (`AP 0.2056→0.3066`, `AP75 0.1138→0.2058`, `FROC50@0.425 0.5117→0.6583`, `box_refine AP75→0.4355`) while hurting `Arm D seg_only` via shared-decoder gradient interference (`AP 0.6017`, `FP50 0.8683`). Any future CUDA follow-up should test stop-gradient / two-stage decoder preservation and `train1000+` FCOS schedules rather than replacing `Arm C` with single-stage joint training.

### 5.1 Scientific Motivation & Causal Hypothesis
Phase 16C.1 proved that DINOv3 Full-MVR FCOS suffers primarily from high-IoU bounding-box localization errors rather than missing candidates, while Phases 16C.6–16C.7 showed that `DinoUNetInspired` trained with box-constrained Otsu thermal silhouette pseudo-masks reaches `AP 0.6809 / AP75 0.8119` (`val600`) at `24 ms/img` yet relies on connected-component box extraction that remains sensitive to calibration transfer (`seq 052` FP/img `0.695`) and tiny-object area cutoffs. `MR-23` tests whether sharing a `DinoUNetInspired` decoder across a **joint FCOS detection head + thermal pseudo-mask segmentation head** transfers dense silhouette localization into direct FCOS box regression while improving calibrated false-positive control. *(This is distinct from the retired legacy stride-8 U-Net FCOS experiment, which lacked `SpatialPriorPyramid`/`FAPM` and box-constrained thermal pseudo-mask multi-task supervision.)*

### 5.2 Controlled Four-Arm Comparison
All four arms share the frozen DINOv3 ViT-S/16 backbone (`facebook/dinov3-vits16-pretrain-lvd1689m`), matched `ForestPersonsIR` `train400`, `calibration100`, and `validation600` (`val600`) partitions, identical training budgets (epochs, batch size, optimizer/LR schedule, FP32 reference precision), and identical controlled random seeds:

| Arm | Architecture | Supervision | Causal Role |
|---|---|---|---|
| **Arm 1** | `DINOv3 (frozen) + Full-MVR + FCOS` | Box detection (`L_FCOS`) | Canonical Full-MVR FCOS baseline under matched resolution/budget/seeds |
| **Arm 2** | `DINOv3 (frozen) + Dino U-Net decoder + FCOS head` | Box detection (`L_FCOS`) | Isolates `SpatialPriorPyramid + FAPM + U-Net` decoder representation without mask supervision |
| **Arm 3** | `DINOv3 (frozen) + Dino U-Net decoder + segmentation head` | Thermal Otsu pseudo-mask (`L_segmentation`) | Matched Phase 16C.6/16C.7 segmentation-to-box baseline |
| **Arm 4** | `DINOv3 (frozen) + shared Dino U-Net decoder + joint FCOS & segmentation heads` | Joint multi-task `L_total = L_FCOS + lambda_seg * L_segmentation` | Tests whether auxiliary thermal pseudo-mask supervision sharpens shared decoder features for FCOS localization and detection–segmentation consistency |

### 5.3 Multi-Task Objective & Controlled Investigation Factors
- **Joint Objective (Arm 4):**
  $$L_{\text{total}} = L_{\text{FCOS}} + \lambda_{\text{seg}} \, L_{\text{segmentation}}$$
- **Planned Controlled Factors:**
  1. **Segmentation loss weight (`lambda_seg`):** Bounded deterministic sweep (e.g., `lambda_seg ∈ {0.25, 0.5, 1.0, 2.0}`) selected strictly on `calibration100` / pilot development rules without touching protected `test1376`.
  2. **Shared decoder features:** Explicit comparison of shared U-Net decoder tap(s) feeding the FCOS head vs. the dense segmentation head (recording exact feature strides and channel widths).
  3. **Spatial resolution:** Matched pilot resolution (`256×320` for direct Phase 16C.6/16C.7 comparability, with an optional matched higher-resolution CUDA arm such as `384×512` / `512×640` so no cross-arm resolution confound is introduced).
  4. **Inference calibration:** Calibration-only threshold selection on `calibration100` at both the canonical `<= 0.425` FP/image budget and conservative `<= 0.30` FP/image budget (for Arm 1/2/4 FCOS confidence/NMS, Arm 3 mask/area/score post-processing, and Arm 4 optional cross-head gating), preserving the historical `cal100`/`val600` exposure caveat.
  5. **Detection–segmentation consistency (Arm 4):** Quantify box-vs-mask foreground IoU/overlap, whether mask-consistency scoring suppresses FCOS false positives without sacrificing recall, and how direct FCOS boxes compare against mask connected-component boxes on the same shared decoder.

### 5.4 Metrics, Integrity Guards & Conditional RGB / CUDA Extension
- **Mandatory Metrics (all 4 arms, applying the 2026-12-11 SAR Evaluation Protocol):** Standard COCO `AP`, `AP50`, `AP75`, `AR@100` PLUS strictly separate `AP25`, independent one-to-one `Recall@IoU25/50/75`, `Precision`, `F1`, `FP/image@IoU25/50/75`, `FROC@IoU25` and `FROC@IoU50` at `0.15 / 0.25 / 0.30 / 0.35 / 0.425` FP/image, center localization error (`px` and normalized), predicted-to-GT box area ratio, wall inference latency (`ms/image`), peak memory (`MiB`), and trainable parameter count — logged online to W&B (`aggregate-only`) with local CSV/JSON exports and cumulative workbook update.
- **Protected Splits & Checkpoints:** Preserve `ForestPersonsIR test1376` and all RGB protected test splits untouched during pilot development; never overwrite existing SHA-256-verified checkpoints in `configs/checkpoints.json`.
- **Conditional Extension Gate:** Only if the `ForestPersonsIR` thermal pilot demonstrates clear, reproducible gains in high-IoU localization (`AP75` / `FROC IoU75@0.425`) and/or calibrated FP control over Arms 1–3, extend `MR-23` to:
  1. **RGB (`ForestPersons`)** with matched 4-arm box-mask / weakly-supervised mask ablation; and
  2. **Full-dataset training on external CUDA GPUs** (running independent arms, `lambda_seg` values, and seeds via cluster single-GPU jobs or SLURM job arrays, with multi-sequence calibration prior to any single locked test evaluation).

---

## 6. `MR-26` Experimental Specification & Verified Verdict — Small-Target Connected-Component Area & Post-Processing HPO for `DinoUNetInspired`

- **Priority:** `P5G`
- **Status:** **`COMPLETED`** (`2026-12-12`, W&B [`l84tk8om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/l84tk8om), [`docs/reports/mr26_small_target_adaptive_postproc_2026-12-12.md`](../reports/mr26_small_target_adaptive_postproc_2026-12-12.md); zero retraining, zero downloads, protected `TEST` strictly locked). Preserve canonical Phase 16C.7/MR-23 presets on `ForestPersonsIR`; use `Method F` (`F_mv_rescue_a16`) for `dino_unet_pseudo_mask` on calibrated multi-view AOS (`+8.75 pp` LOSO `R25` at `FP25 = 0.233`); pair `min_area = 16–32` with SAHI tiling on high-altitude `POP`.
- **Scientific Motivation:** Phase 16C.7 locked `min_area = 64 px` at `256×320` on `ForestPersonsIR` (`calibration100`), which suppressed `0/1,264` TPs on `AOS MR-18A` (`min` TP area `83 px`) but missed tiny `~20×20 px` real `IAOS Figure 5` targets (`0.0` hit rate in MR-20A) whereas `MR-23 Arm C` (`min_area = 32 px`) recovered them (`0.7` hit rate).
- **Planned Scope (Calibration-Only, Zero Retraining, Protected `TEST` Locked):**
  1. Deterministic sweep over `min_area ∈ {4, 8, 16, 24, 32, 48, 64}` px on cached FP32 probability maps.
  2. Resolution-normalized minimum-area thresholds (`area / (H · W)`) for scale-consistent transfer across `ForestPersonsIR`, high-altitude `POP`, `AOS`, and `WiSARD`.
  3. Confidence-dependent component area gating (allowing small high-confidence detections while pruning low-confidence speck noise).
  4. Multi-view (`MR-25`) and temporal (`MR-20B`) support as noise filters enabling smaller single-frame `min_area` without violating `<= 0.30 / 0.425` FP/image SAR budgets.
