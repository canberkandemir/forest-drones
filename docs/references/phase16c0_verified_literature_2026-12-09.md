# Phase 16C.0 Verified Literature and Official Sources

**Search cutoff:** 2026-12-09. Only primary papers, official repositories and
official dataset records are used to set the roadmap. Published metrics are not
treated as local ForestPersons results.

## Foundation and detector sources

- **DINOv3:** [official repository](https://github.com/facebookresearch/dinov3)
  and [paper](https://arxiv.org/abs/2508.10104). The official checkpoint matrix
  matters for compatibility: locally used web-pretrained ViT-S/16 is not
  interchangeable with larger satellite-pretrained variants.
- **DEIMv2:** [official repository](https://github.com/Intellindust-AI-Lab/DEIMv2)
  and [paper](https://arxiv.org/abs/2509.20787). DEIMv2 combines DINOv3-derived
  backbones with a Spatial Tuning Adapter and DETR-family detector. The official
  L variant is the relevant DINOv3 ViT-S/16 candidate; the locally evaluated S
  model uses a distilled ViT-Tiny. The repository license requires separate
  review for commercial/company use.
- **D-FINE:** [official repository](https://github.com/Peterande/D-FINE) and
  [paper](https://arxiv.org/abs/2410.13842). Fine-grained Distribution
  Refinement and Global Optimal Localization Self-Distillation make it a
  localization-oriented external system baseline, not a continuation of the
  failed FCOS DFL branch.
- **RT-DETR:** [official repository](https://github.com/lyuwenyu/RT-DETR) and
  [paper](https://arxiv.org/abs/2304.08069). The NMS-free family has already
  been evaluated locally through a bounded RT-DETR-L train400 pilot; it is not
  a new Phase 16C architecture.
- **RF-DETR:** [official repository](https://github.com/roboflow/rf-detr) and
  [paper](https://arxiv.org/abs/2511.09554). It uses DINOv2, with PE-Core-T in
  some smallest variants, so it must be reported as a different-backbone
  external detector. Model-size-dependent licensing must be checked before use.
- **TOOD:** [ICCV 2021 paper](https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html).
  The LogXY TOOD-inspired bounded pilot is already complete and negative; its
  mechanisms should not be reintroduced under a new phase name.
- **DINO detector:** [paper](https://arxiv.org/abs/2203.03605) and
  [official repository](https://github.com/IDEA-Research/DINO). It is distinct
  from the DINOv3 representation backbone and is relevant only as DETR-family
  context.

## Dataset and generalization sources

- **AIResQ:** [Scientific Data article](https://www.nature.com/articles/s41597-026-07663-9),
  [full dataset record](https://zenodo.org/records/19677785), and
  [public AIResQ Benchmark record](https://zenodo.org/records/17405074). The
  benchmark provides 1,988 real-drone thermal images at 640×512 with person
  labels and is the strongest newly identified independent thermal test.
- **NOMAD:** [official repository](https://github.com/ArtRuss/NOMAD). The local
  actor/location-disjoint protocol is prepared, but official image delivery is
  blocked by provider quota; no mirror is approved.

## Recent small-object context, not immediate experiments

- **SET — Spectral Enhancement for Tiny Object Detection:**
  [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_SET_Spectral_Enhancement_for_Tiny_Object_Detection_CVPR_2025_paper.pdf).
  Its spectral mechanism is relevant to tiny-object representation, but no
  verified local implementation or controlled fit to the current gap exists.
- **Uncertainty-Aware Gradient Stabilization for Small Object Detection:**
  [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Sun_Uncertainty-Aware_Gradient_Stabilization_for_Small_Object_Detection_ICCV_2025_paper.pdf).
  Its localization-as-classification direction overlaps the already negative
  distributional-regression evidence and is not prioritized without a new
  mechanism-specific justification.

## Interpretation rule

Official COCO or source-dataset numbers are architecture context only. A method
enters the LogXY evidence base only after a split-matched local evaluation with
fixed provenance, calibration-only operating-point selection and explicit
FP/image reporting.
