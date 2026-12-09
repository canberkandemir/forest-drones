# Phase 16C.0 — Research Gap Audit and Remaining Experiment Plan

**Date:** 2026-12-09
**Scope:** audit and planning only; no model training, inference, evaluation,
download, installation or checkpoint change was performed.

## Executive conclusion

The remaining work should not reopen the broad FCOS-localization search. The
canonical holdout1200 decomposition already shows that Frozen MVR has nearly
the same IoU>=0.50 candidate coverage as YOLO11s (1,356 versus 1,382 GT), but
far fewer accurately localized boxes at IoU>=0.75 (657 versus 1,012). Ranking,
NMS and thresholding explain some final misses, especially at visibility 20,
but GT-informed removal of background and duplicate predictions changes
Frozen AP75 only from 0.2741 to 0.2795. The principal unresolved RGB problem is
therefore high-IoU localization, not a missing postprocessing trick.

The recommended sequence is:

1. close uncertainty in the canonical saved-prediction comparisons with a
   paired, released-folder-grouped bootstrap and FROC analysis;
2. obtain a genuinely independent thermal generalization result on the public
   AIResQ Benchmark without threshold tuning;
3. test one capacity-matched block-9 + block-12 DINOv3 feature combination,
   motivated by measured complementarity rather than another generic pyramid;
4. complete the interrupted clean-B400 LoRA arm on suitable CUDA hardware;
5. if licensing and external CUDA access are resolved, test DEIMv2-L, the
   official DEIMv2 variant that uses DINOv3 ViT-S/16.

The exact first proposed experiment is saved-prediction statistical validation.
It needs no model compute and prevents additional single-seed point estimates
from being over-interpreted.

## Evidence reviewed

The audit reconciled all 187 registry rows, `PROGRESS.md`, the original one-page
internship workplan, canonical benchmark reports, Phase 16A.13–16A.17,
Phase 16B, detector/decoder/localization reports, local implementations,
prepared CUDA configurations and checkpoint inventories. An old `prepared` or
`blocked` row was not treated as open when a later row completed, superseded or
invalidated it.

### Original workplan coverage

| Workplan direction | Verified state at 2026-12-09 | Remaining gap |
|---|---|---|
| ForestPersons/above-canopy data and splits | Extensive RGB, thermal, AOS, SARD, POP and RGBT audits/evaluations completed | Independent thermal benchmark still valuable; NOMAD images blocked by provider quota |
| YOLO, DETR-family, Deformable R-CNN, RX/EfficientAD | YOLO11s, RT-DETR-L, custom DETR, DEIMv2-S zero-shot, RX and EfficientAD completed | Published DETR-R50/DCN Faster R-CNN remain CUDA-only completeness baselines, not urgent scientific gaps |
| DINOv3 heads, frozen/LoRA, patch anomaly, web/satellite | Broad head/localization matrix and bounded web/satellite work completed | A DINOv3 ViT-S detector with a modern multi-scale DETR head remains untested |
| Multi-view/time and RGB–thermal fusion | AOS/RGBT feasibility, registration, fusion pilots and DINO-WM feature prediction completed | No verified geometry/track/action dataset supports a stronger causal temporal claim |
| Edge optimization | Profiling, FP16 failure, depth reduction and ANN2SNN completed | Hardware deployment/quantization remains engineering work, outside Phase 16C research priority |

## What is already answered

### Canonical detector gap

| Model, matched holdout1200 | AP | AP75 | Recall | FP/image | GT IoU>=0.75 |
|---|---:|---:|---:|---:|---:|
| YOLO11s train5000 | 0.5710 | 0.6247 | 0.9062 | 0.3367 | 1,012/1,461 |
| Frozen DINOv3 Full-MVR FCOS | 0.3628 | 0.2741 | 0.8371 | 0.3750 | 657/1,461 |
| LoRA DINOv3 Full-MVR FCOS | 0.3660 | 0.2657 | 0.8392 | 0.3933 | 648/1,461 |

Frozen final misses were attributed to NMS (115), top-k truncation (40), the
locked threshold (34) and localization (33). Visibility-20 IoU75 coverage was
137/79/83 for YOLO/Frozen/LoRA. These counts show that both localization and
candidate ordering matter, but the 355-box YOLO–Frozen high-IoU gap cannot be
recovered by postprocessing alone.

### Completed localization mechanisms that must not be repeated

- GIoU, CIoU, DFL, global box scaling, central-top4 assignment, geometric and
  IoU-supervised centerness, quality-aware scoring and multiple NMS variants;
- shared versus decoupled FCOS, FPN, stride-8, higher input resolution,
  intermediate-layer and Full-MVR ablations;
- lightweight U-Net, TOOD-inspired head, custom DETR, two-stage RoI refinement
  and RTMDet-inspired overlap audit;
- multi-scale TTA, tiled inference, vegetation/occlusion augmentation,
  hard-example and visibility-aware sampling.

The RoI refiner did improve matched AP75 by 0.035 and raw IoU75 coverage by
5.87 points, but failed the FP budget and produced subgroup trade-offs. A new
generic residual box-refinement head would repeat that question.

### Feature evidence that supports one remaining ablation

In the matched train400 RGB ablation, block 9 produced the best ranked metrics
(AP 0.2163, AP75 0.0732), while Full-MVR preserved the strongest raw accurate-
box coverage. Block 9 and block 12 had low mean cosine similarity (0.2845), and
98 GT were covered only by block 9 versus 46 only by Full-MVR. The pairwise
3+6 and 9+12 combinations and learned weighting were not executed. This
supports exactly one capacity-matched 9+12 combination before considering any
learned multi-layer weighting.

### Generalization and statistical limitations

- Canonical YOLO/Frozen/LoRA holdout results are single-seed point estimates.
- The released-folder isolation experiment reduced AP 0.2276→0.1453 and recall
  0.6256→0.5251; its paired group-bootstrap recall gap was
  -0.1011 with 95% CI [-0.1818, -0.0258]. A folder is the strongest verified
  grouping unit, not proven physical scene identity.
- No canonical matched FROC analysis exists. The local evaluator is tested
  against `pycocotools`, but uncertainty is not consistently reported.
- The frequently examined holdout1200 and thermal test1376 are not pristine
  researcher-unseen tests and must not be used for new selection.

## Candidate reassessment

| Candidate | New information | Audit disposition |
|---|---|---|
| Modern detector / DEIMv2-L | DEIMv2-L is the official DINOv3 ViT-S/16 variant; STA creates stride-8/16/32 features and a DETR-family head directly targets the measured localization gap | Retain, conditional on license and external CUDA; bounded train400 first |
| D-FINE-S | Its fine-grained distribution refinement is localization-oriented, but it changes the complete detector/backbone and is not a DINOv3-head isolation | Retain only as an external system baseline after DEIMv2-L |
| RF-DETR | Official implementation uses DINOv2 (or PE-Core-T for small variants), not DINOv3 | Defer; useful external benchmark, not a DINOv3 decoder result |
| Image-level person-presence classification | ForestPersons train5000 has no annotation-free images; unannotated ForestBelongings regions are not verified person-free | Remove until verified negative images exist |
| Patch-level presence classification | Would overlap completed anomaly and hard-negative studies and would not directly solve box localization | Remove from immediate roadmap |
| Box-coordinate refiner | Lightweight RoI residual refinement was already completed and failed the full operating criteria | Remove; do not rename and repeat |
| 9+12 feature combination | Untested, capacity-matchable and supported by measured representational complementarity | Retain as the smallest local model experiment |
| Multi-seed statistical validation | Canonical claims are mostly single-seed and lack grouped paired uncertainty/FROC | Highest priority; saved predictions first, then selective replication |
| Clean-B400 LoRA completion | Six of 20 epochs completed before MPS resource stop; no final evaluation exists | Retain as CUDA completion of an unfinished matched arm |
| Thermal YOLO train3000 | Train1000 is already strong; train3000 stopped early and calibration transfer remains poor | Comprehensive tier only |
| Published DETR-R50 / Deformable Faster R-CNN | Prepared MMDetection/CUDA workflows exist; no local reproduced result | Supervisor-completeness tier only; not a current hypothesis test |

## Proposed experiment specifications

The complete machine-readable version is
`docs/benchmarks/phase16c0_remaining_experiments_2026-12-09.csv`.

### 1. Canonical paired statistical validation — first experiment

- **Question:** which matched YOLO/Frozen/LoRA differences are stable across
  released acquisition folders and across FP budgets?
- **Inputs:** immutable holdout1200 GT and saved predictions only.
- **Protocol:** one-to-one matching; AP/AP50/AP75/AR@100; recall/R20/R40;
  paired folder bootstrap (10,000 resamples); FROC and recall at fixed
  0.15/0.25/0.35/0.425 FP/image; multiplicity-controlled pairwise intervals.
- **Integrity:** no threshold selection or model selection on holdout1200;
  historical exposure stated prominently; folders are grouping proxies.
- **Compute:** CPU, approximately 1–3 hours including validation and plots;
  negligible disk and no model inference.
- **Completion criterion:** reproducible tables/curves, bootstrap seeds and
  evaluator parity; this is inferential closure, not a model acceptance gate.

### 2. AIResQ Benchmark locked thermal transfer

- **Question:** do ForestPersonsIR-trained detectors generalize to a genuinely
  independent airborne thermal collection?
- **Data:** public AIResQ Benchmark, 1,988 real-drone 640×512 thermal images
  with person labels; preserve its official provenance and license.
- **Models:** frozen train1000 MVR, LoRA train3000 MVR and thermal YOLO train1000.
- **Protocol:** immutable source calibration thresholds; no benchmark tuning;
  AP/AP75/AR/recall/FROC/FP-image plus size and available metadata strata.
- **Compute:** M4 inference is feasible but several hours; CUDA optional.
- **Blockers:** acquisition authorization, checksum/integrity audit and exact
  annotation conversion must precede inference.

### 3. Capacity-matched block-9 + block-12 fusion

- **Question:** can complementary mid/late DINOv3 representations improve
  accurate boxes without recreating an FPN?
- **Architecture:** frozen cached blocks 9 and 12; equal-width projections into
  the same total aggregate channel budget as the matched control; one fusion
  operation; unchanged shared FCOS, Smooth L1 and all-cell assignment.
- **Pilot:** clean train400, one seed, identical initialization/exposures;
  compare block9, Full-MVR and 9+12 on calibration200/val600 only.
- **Metrics:** AP/AP75/AR, IoU50/75 coverage, recall/R20/R40, FP/image, latency,
  trainable parameters and memory.
- **Compute:** about 20–35 minutes MPS training plus cached-feature evaluation;
  no new backbone cache is expected because blocks 9/12 already exist.

### 4. Clean-B400 LoRA completion

- **Question:** does q/v LoRA improve label efficiency under a protected-clean
  B400 protocol once the matched 20-epoch arm is actually complete?
- **Protocol:** resume only after optimizer, scheduler, RNG and manifest hashes
  validate; otherwise restart just this arm with the frozen seed/config.
- **Hardware:** external CUDA with at least 24 GB preferred. The M4 run reached
  12.76 GB MPS driver allocation and near-exhausted swap at epoch 6.
- **Metrics:** the frozen/YOLO B400 matrix plus grouped uncertainty where group
  metadata permit. No holdout tuning.

### 5. DEIMv2-L DINOv3 ViT-S/16 bounded pilot

- **Question:** does a DINOv3 ViT-S spatial tuning adapter plus a modern
  NMS-free DETR head improve high-IoU localization over matched FCOS?
- **Protocol:** clean train400 first; same images and evaluation; retain official
  DEIMv2 losses/preprocessing and label it a system comparison, not a head-only
  ablation. Compare with matched FCOS and existing RT-DETR-L.
- **Hardware:** CUDA 24 GB preferred; MPS training requires CPU fallback for
  `grid_sampler_2d_backward` and the official trainer remains CUDA-oriented.
- **Blockers:** DEIMv2 license/company-use approval and official L weights.

## Three execution plans

### Minimal essential plan

1. canonical paired statistical validation;
2. AIResQ locked zero-shot thermal evaluation, after acquisition approval;
3. clean-B400 LoRA completion on external CUDA.

This closes the strongest current claims without opening another architecture
search.

### Recommended scientific plan

The minimal plan plus:

4. capacity-matched block-9 + block-12 pilot;
5. DEIMv2-L train400 pilot if license and CUDA access are resolved;
6. three-seed RT-DETR-L replication under the clean/folder-aware protocol if
   its existing single-seed localization advantage remains decision-relevant.

### Comprehensive supervisor-completeness plan

The recommended plan plus:

7. D-FINE-S matched external-system baseline;
8. thermal YOLO train3000 completion;
9. published DETR-R50 and Deformable Faster R-CNN reproduction in the prepared
   CUDA/MMDetection environment;
10. RF-DETR-S external benchmark, explicitly labeled DINOv2-based;
11. NOMAD evaluation if the official download quota is lifted.

## Parallelization and hardware gates

| Work | M4/MPS | External CUDA | Parallelization |
|---|---|---|---|
| Saved-prediction statistics | Preferred CPU | Not needed | Can run while data access is arranged |
| AIResQ audit/inference | Feasible, slow | Optional | Dataset integrity first; model evaluations sequential on M4 |
| 9+12 cached-feature pilot | Feasible | Optional | One training job at a time on MPS |
| Clean-B400 LoRA | Unsafe to finish on 16 GB M4 | 24 GB preferred | Independent of AIResQ and statistics |
| DEIMv2-L / D-FINE | Fallback-heavy or unverified | 24 GB preferred | Run only after license/weight gates |
| MMDetection baselines | Unsupported custom CUDA operations on MPS | 16–24 GB; pinned legacy stack | Isolated environment/job |

Before scheduling external jobs, record actual GPU model/count/VRAM, scheduler,
wall-time, shared storage, network/download policy, container/module support and
W&B egress. “20 nodes” is not evidence of 20 usable GPUs.

## Pruned roadmap

Do not schedule additional generic FCOS loss/assignment/NMS/confidence variants,
global scaling, DFL, TOOD/RTMDet-inspired heads, RoI refinement, FPN/stride-8,
high-resolution/U-Net decoders, tiled inference, augmentation/sampling, anomaly
proposalization, unverified RGB–thermal fusion, action-free temporal predictor
variants or image-level presence classification without verified negatives.

Learned layer weighting is conditional on a positive 9+12 result. Pair 3+6 is
not prioritized because both individual layers were materially weaker and no
strong complementarity result supports it. Longer train5000 LoRA is also not a
priority; the clean-B400 unfinished arm is the defensible LoRA closure.

## Literature boundary

Literature was checked through 2026-12-09 using official repositories, papers
and dataset records. The verified source list is
`docs/references/phase16c0_verified_literature_2026-12-09.md`. New papers were
used to refine priorities, not to substitute published COCO numbers for local
ForestPersons evidence.

## Audit status

Phase 16C.0 is complete as a research audit. All experiments above remain
unexecuted. The next action is the saved-prediction statistical validation,
followed by its own implementation authorization and immutable protocol.
