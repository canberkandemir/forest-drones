# Phase 16C Research Roadmap

**Frozen on:** 2026-12-09
**Authority:** supersedes future-action recommendations in the 2026-10-22
roadmap; it does not rewrite historical experiment status.

## Ordered roadmap

Execution phase 16C.2 is the AIResQ benchmark listed under 16C.4 in the original planning CSV.

| Order | Work item | Scope | Gate before execution | Expected output |
|---:|---|---|---|---|
| 1 | Canonical paired statistical validation (completed) | Minimal | Saved prediction/GT hashes and folder IDs matched | 10,000 paired folder resamples and matched-budget FROC |
| 2 | AIResQ Benchmark locked thermal transfer | Minimal | Acquisition authorization, checksum and annotation audit | Independent no-retuning thermal benchmark |
| 3 | Clean-B400 LoRA completion | Minimal | CUDA allocation and exact resume-state validation | Completed matched few-shot LoRA arm |
| 4 | Block9 + block12 capacity-matched fusion | Recommended | Existing caches readable; implementation tests pass | One clean train400 representation pilot |
| 5 | DEIMv2-L DINOv3 ViT-S pilot | Recommended | License/company approval, official weights, CUDA environment | One bounded modern DINOv3 detector comparison |
| 6 | RT-DETR-L two-seed replication | Recommended | Exact clean protocol and compute budget | Three-seed localization/budget estimate |
| 7 | D-FINE-S system baseline | Comprehensive | Official environment and weights | Localization-focused external detector baseline |
| 8 | Thermal YOLO train3000 completion | Comprehensive | Resume or restart decision fixed before execution | Data-scaling closure |
| 9 | DETR-R50 and Deformable Faster R-CNN | Supervisor completeness | Legacy CUDA/MMCV environment | Reproduced originally requested baselines |
| 10 | RF-DETR-S | Comprehensive | Model-size license and environment approval | DINOv2-based external detector benchmark |
| 11 | NOMAD zero-shot | Data-dependent | Official quota lifted and files validated | Actor/location-disjoint cross-dataset benchmark |

## Stop conditions between stages

- Do not move from statistical validation to a new architecture merely because
  a point estimate is higher; preserve paired uncertainty and FP budgets.
- Do not access AIResQ labels for threshold selection.
- Do not run LoRA on the M4 if the validated resume still approaches the
  previous 12.76 GB MPS driver allocation and swap exhaustion.
- Do not start DEIMv2-L without resolving its non-commercial license for the
  intended company/internship context.
- Do not call DEIMv2-S or RF-DETR a matched DINOv3 ViT-S head experiment.
- Do not launch the comprehensive tier until the minimal tier is documented.

## Explicitly retired or conditional directions

Retired: generic FCOS loss, assignment, NMS and confidence changes; DFL;
global box scaling; TOOD/RTMDet-inspired heads; a second generic RoI refiner;
FPN/stride-8/high-resolution/U-Net; tiled inference; additional sampling or
augmentation; anomaly proposalization; image-level presence classification
without verified negatives; unverified RGB–thermal fusion; more action-free
DINO-WM variants.

Conditional: learned layer weighting only after a useful 9+12 result; published
CUDA baselines only for supervisor completeness; RF-DETR only as a different-
backbone system baseline; NOMAD only through its official source.

## External compute intake checklist

Before any CUDA job, record GPU model/count/VRAM, scheduler and wall-time,
storage mount, internet/weight policy, container/module availability, W&B
egress, CUDA/PyTorch compatibility and checkpoint transfer/checksum procedure.
No plan assumes that a stated node count equals an available GPU count.

The detailed scientific rationale and per-experiment specifications are in
`docs/reports/phase16c0_research_gap_audit_2026-12-09.md`; the authoritative
machine-readable table is
`docs/benchmarks/phase16c0_remaining_experiments_2026-12-09.csv`.
