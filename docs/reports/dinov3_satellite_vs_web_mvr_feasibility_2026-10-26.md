# DINOv3 satellite-versus-web MVR-FCOS comparison: compatibility audit

Date: 2026-10-26
Status: **prepared design; blocked before implementation**
Execution: no checkpoint download, feature extraction, training, or evaluation

## Verified checkpoint availability

The current ForestPersons detector uses
`facebook/dinov3-vits16-pretrain-lvd1689m`: web-pretrained ViT-S/16, about 21M
parameters, 384-dimensional patch tokens, 12 transformer blocks, six attention
heads, patch size 16, and four register tokens.

Meta does **not** publish a SAT-493M ViT-S/16 checkpoint. The official satellite
release contains only:

- `facebook/dinov3-vitl16-pretrain-sat493m` (ViT-L/16, about 300M parameters);
- `facebook/dinov3-vit7b16-pretrain-sat493m` (ViT-7B/16, about 6.7B parameters).

An open upstream request specifically asks Meta to release SAT-493M ViT-S/16,
confirming that it is not currently available. A satellite checkpoint therefore
cannot be loaded into the existing ViT-S architecture or compared by swapping
weights. Such a load would mismatch depth, hidden width, attention heads, and
all transformer tensors.

## Smallest valid alternative

The smallest architecture-controlled comparison is:

| Arm | Official checkpoint | Architecture |
|---|---|---|
| Web | `facebook/dinov3-vitl16-pretrain-lvd1689m` | ViT-L/16, 24 blocks, width 1024, 16 heads |
| Satellite | `facebook/dinov3-vitl16-pretrain-sat493m` | ViT-L/16, 24 blocks, width 1024, 16 heads |

Both models use patch size 16 and return one class token, four register tokens,
and patch tokens. Inputs may be larger than 224 as long as both dimensions are
multiples of 16; otherwise the official implementation crops to the nearest
smaller multiple. The existing LogXY patch-grid resize already enforces this
multiple, and its "last `grid_height * grid_width` tokens" extraction remains
conceptually valid.

The preprocessing is intentionally **not interchangeable**:

| Weights | RGB mean | RGB standard deviation |
|---|---|---|
| LVD-1689M web | `(0.485, 0.456, 0.406)` | `(0.229, 0.224, 0.225)` |
| SAT-493M satellite | `(0.430, 0.411, 0.296)` | `(0.213, 0.156, 0.143)` |

Each official processor must be used. This is an unavoidable part of each
pretrained representation, not a tunable advantage.

Both Hugging Face repositories are gated and use the DINOv3 License. Access
requires accepting Meta's terms. Because this work occurs in a company
internship, the complete DINOv3 License must be reviewed with the supervisor
before downloading or using the weights; the repository label alone is not a
sufficient commercial-use determination.

## Why current ViT-S MVR artifacts cannot be reused

The current Full-MVR implementation and caches are tied to ViT-S:

- feature width 384 rather than 1024;
- 12 transformer blocks rather than 24;
- existing MVR layers 3/6/9/12 rather than a depth-matched ViT-L choice;
- MVR input projections and all trained FCOS/MVR weights have ViT-S shapes;
- cached tensors contain web ViT-S activations, not ViT-L activations.

Neither the Frozen nor LoRA ViT-S MVR checkpoint can initialize a ViT-L readout
strictly. Reusing it partially would confound pretraining with architecture and
head initialization. A valid ViT-L comparison needs fresh, identically seeded
heads in both arms.

## Proposed matched ViT-L protocol

If the user approves re-scoping from ViT-S to ViT-L, implement one generic
backbone specification and verify it before any training:

1. Load the two official ViT-L/16 checkpoints separately.
2. Use official per-checkpoint normalization and the same patch-grid resize.
3. Read four depth-relative layers, proposed as 6/12/18/24 for both arms.
4. Parameterize Full MVR for input width 1024 while preserving identical
   fine/native/coarse branches, FCOS towers, losses, assignment, decoding, and
   NMS across arms.
5. Initialize both MVR-FCOS heads from the same random seed. Do not reuse the
   ViT-S head.
6. Freeze both ViT-L backbones. Train only matched MVR-FCOS heads.
7. Use the same train5000 order, epochs, AdamW settings, scheduler, augmentations,
   short-side resolution, gradient accumulation, and checkpoint-selection rule.
8. Select confidence thresholds on calibration200 only, then apply them once to
   holdout1200. Audit exact-image and sequence-folder overlap and preserve the
   existing warning that calibration/holdout are not proven scene-disjoint.

The primary comparison is web ViT-L versus satellite ViT-L. Existing ViT-S
results are contextual references only, not an architecture-controlled arm.

## Planned evaluation

- COCO AP, AP50, AP75, and AR@100;
- recall, precision, TP/FP/FN, and FP/image at calibration-selected thresholds;
- R20/R40/R70/R100;
- matched FP/image budgets 0.15/0.25/0.35/0.425, with actual holdout FP rate;
- latency and peak MPS memory measured independently per arm;
- paired per-GT recovered/lost detections and image-level bootstrap intervals;
- recall by GT box area and localization-error examples.

## Required tests before execution

No tests were added in this audit because implementing a ViT-L path before
approval would violate the compatibility stop condition. The approved
implementation must add focused tests for:

- rejecting ViT-S weights/configuration in a ViT-L model and vice versa;
- exact model ID, width, depth, patch size, register-token count, and selected
  hidden-state indices;
- web and satellite normalization values;
- identical ViT-L patch-grid and MVR output shapes;
- independent x/y box scaling and decode round trips;
- strict head checkpoint metadata and cross-arm configuration equality;
- train5000/calibration200/holdout1200 exact-image leakage checks.

## Resource assessment and blockers

- Each official ViT-L safetensors file is approximately 1.21 GB; both require
  roughly 2.42 GB plus Hugging Face cache overhead.
- A ViT-L backbone has about 300M parameters, versus 21M for current ViT-S.
- Previous local LogXY smoke tests showed ViT-L at short side 336 is workable,
  while trainable short-side-672 execution caused MPS out-of-memory on the
  16 GB Mac. Frozen forward extraction may still fit at 672, but it has not been
  validated as a complete train5000 caching workflow.
- Raw four-layer float16 ViT-L MVR features at short side 672 are approximately
  25.8 MB per 1920x1080 image. Train5000 + calibration200 + holdout1200 would be
  about 165 GB **per backbone** before filesystem/container overhead, making
  simultaneous matched caches impractical on the currently documented disk.
- At short side 336, the corresponding estimate is about 6.4 MB/image, or about
  41 GB per backbone for 6,400 images. Two retained caches still approach 82 GB.
- Sequential cache/train/evaluate could lower peak disk, but deleting one arm's
  cache would weaken reproducibility. An external artifact disk is preferable.
- A 336-resolution experiment is feasible in principle but no longer matches
  the established 672-resolution ViT-S MVR protocol. Both ViT-L arms would
  remain internally matched.

## Exact execution order after approval

There is deliberately no training command yet: the current scripts hard-code
ViT-S assumptions, so presenting a command would be unsafe. After explicit
approval of the ViT-L re-scope, implementation should expose the following
new CLIs and the execution order should be:

```text
1. verify_dinov3_vitl_pair.py        # gated access, configs, processors, shapes
2. cache_dinov3_vitl_mvr_features.py # web train5000/calibration200/holdout1200
3. train_dinov3_vitl_mvr_fcos.py     # web frozen arm
4. evaluate_dinov3_vitl_mvr_fcos.py  # web calibration only
5. cache_dinov3_vitl_mvr_features.py # satellite, separate cache root
6. train_dinov3_vitl_mvr_fcos.py     # satellite frozen arm, matched seed/order
7. evaluate_dinov3_vitl_mvr_fcos.py  # satellite calibration only
8. compare_dinov3_vitl_pretraining.py# lock thresholds, evaluate holdout once
```

These filenames are a design specification, not existing entry points. They
must not be invoked until implemented and tested.

## Decision

**BLOCKED for the requested ViT-S comparison.** There is no official
SAT-493M ViT-S/16 checkpoint. The scientifically valid alternative is a new,
matched frozen ViT-L/16 web-versus-satellite experiment, preferably at short
side 336 on this Mac or at 672 only after a storage and frozen-forward smoke
audit. Approval is required because this changes architecture, compute, cache
format, preprocessing, and comparison scope.

## Official sources

- Meta DINOv3 repository/model matrix: https://github.com/facebookresearch/dinov3
- Official satellite checkpoint: https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m
- Official matched web checkpoint: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
- Upstream SAT ViT-S request: https://github.com/facebookresearch/dinov3/issues/317
