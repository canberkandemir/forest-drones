# DINOv3 web-versus-satellite checkpoint and experiment audit

Date: 2026-11-03
Status: **AUDIT COMPLETE — MATCHED ViT-L COMPARISON FEASIBLE; ViT-S SWAP BLOCKED**

## Workplan requirement

Davide's workplan asks the DINOv3-head phase to compare frozen or LoRA-tuned
backbones with web versus satellite weights. It does not require using the
current ViT-S architecture when Meta has no architecture-matched satellite
checkpoint. Model size must therefore be controlled explicitly.

## Verified local checkpoint matrix

| Role | Checkpoint | Architecture | Local state | Preprocessing | Compatibility |
|---|---|---|---|---|---|
| Current web reference | `facebook/dinov3-vits16-pretrain-lvd1689m` | ViT-S/16; 12 blocks; width 384; 6 heads; 4 registers | Complete; 86,406,384-byte safetensors | mean 0.485/0.456/0.406; std 0.229/0.224/0.225 | Compatible with existing ViT-S MVR/FCOS checkpoints and caches |
| Matched web candidate | `facebook/dinov3-vitl16-pretrain-lvd1689m` | ViT-L/16; 24 blocks; width 1024; 16 heads; 4 registers | Complete; 1,212,559,808 bytes; SHA-256 `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179` | same web normalization | Compatible only with a 1024-input head/readout |
| Matched satellite candidate | `facebook/dinov3-vitl16-pretrain-sat493m` | ViT-L/16; 24 blocks; width 1024; 16 heads; 4 registers | Complete; 1,212,559,808 bytes; SHA-256 `4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698` | mean 0.430/0.411/0.296; std 0.213/0.156/0.143 | Architecture-matched to web ViT-L; must use its own processor |
| Larger satellite alternative | `facebook/dinov3-vit7b16-pretrain-sat493m` | ViT-7B/16; about 6.7B parameters | Not local | satellite processor | Not suitable for M4 16 GB and not architecture-matched to available web ViT-L |
| Satellite ViT-S/16 | none officially published | — | Unavailable | — | **Blocked** |

All three local S/L configurations report patch size 16 and image size 224.
The project resize path accepts larger images and rounds both dimensions to a
multiple of 16; patch-token extraction remains compatible. Web and satellite
normalization are part of their pretrained representations and must not be
forced to a common value.

Both ViT-L repositories contain the same DINOv3 License. It grants a limited
royalty-free license subject to its terms, redistribution requirements,
research acknowledgement, legal/privacy compliance and trade controls.
Company use and redistribution should remain subject to supervisor/legal
review; this audit is not a legal determination.

## Completed work: do not repeat

The architecture-controlled reduced-resolution experiment already exists:

- matched official web/satellite ViT-L/16;
- train400, val600, short side 336, two epochs;
- rank-4 q/v LoRA across all 24 blocks;
- matched fresh 1024-input FCOS heads and seed;
- batch 1, accumulation 4 and identical evaluation.

| Metric | Web ViT-L | Satellite ViT-L |
|---|---:|---:|
| AP | 0.1409 | 0.0656 |
| AP50 | 0.4562 | 0.2745 |
| AP75 | 0.0332 | 0.0085 |
| AR@100 | 0.2987 | 0.2435 |
| Recall near 0.425 FP/image | 0.4379 | 0.3057 |
| R20 | 0.2586 | 0.1322 |
| Actual FP/image | 0.3867 | 0.4033 |

This completed pilot found web pretraining stronger in that constrained setup.
It is not a full-data conclusion because it jointly tests small-data LoRA and
a low 336-pixel short side. The existing ViT-L train10 smoke and this train400
pilot should not be rerun.

## Feasibility verdict

An in-place satellite swap for the current ViT-S Full-MVR detector is
scientifically invalid: width, depth, attention tensors, MVR projections, FCOS
input weights and all cached activations differ. No official SAT-493M ViT-S/16
exists.

A valid web-versus-satellite comparison **is feasible** with the two local
ViT-L/16 checkpoints. The most economical comparison is frozen final-layer
ViT-L + fresh FCOS at short side 336. It isolates pretraining without mixing in
LoRA adaptation and avoids the approximately fourfold storage cost of a
four-layer ViT-L Full-MVR cache.

## Recommended controlled comparison

Run exactly two arms:

1. frozen web ViT-L/16 final-layer features + fresh FCOS;
2. frozen satellite ViT-L/16 final-layer features + identically initialized
   FCOS.

Protocol:

- train5000, identical deterministic order, seed and 20 cached-head epochs;
- short side 336 for both arms;
- each checkpoint's official normalization;
- final normalized patch layer only, width 1024;
- same FCOS architecture, initialization tensor seed, Smooth L1, focal and
  centerness losses, optimizer and schedule;
- calibration200-only threshold selection at FP/image <=0.425;
- one locked val600 comparison, explicitly exploratory because val600 has been
  inspected repeatedly;
- report AP/AP50/AP75, AR@100, recall, R20/R40/R70/R100, actual FP/image,
  latency, memory and paired recovered/lost GT.

This is not Full MVR and must be labelled accordingly. A Full-MVR ViT-L study
would answer a different question and require fresh 1024-channel readouts and
four-layer caches for both arms.

## Cost and blockers

- No weight download is needed; both matched weights are local and hash
  verified.
- No train5000 ViT-L feature caches currently exist.
- Estimated float16 final-layer cache is about 9-10 GB per arm for
  train5000+calibration200+val600, versus roughly 37 GB per arm for four layers.
- Current free disk is about 84 GiB, sufficient for two final-layer caches with
  safety margin but not a comfortable reproducible two-arm four-layer cache.
- Existing measured ViT-L short-336 forward latency is about 0.34-0.37 s/image,
  implying roughly 65-75 minutes to extract both 5,800-image cache sets.
- Cached FCOS-head training is expected to require roughly 2-3 hours per arm
  and less than 2 GiB MPS memory; these are estimates, not new measurements.
- Trainable ViT-L short-672 LoRA previously failed near 19.36 GiB MPS
  allocation. It should not be retried locally. Frozen short-672 extraction is
  not validated and is unnecessary for this minimal comparison.
- Existing online LoRA code supports ViT-L model IDs and 1024-input FCOS, but
  the current MVR cache/training workflow assumes ViT-S layer choices and needs
  explicit model metadata before any ViT-L Full-MVR experiment.

## Decision

**READY in principle for one frozen final-layer ViT-L/16 train5000 comparison,
but not executed.** The current ViT-S satellite comparison remains **BLOCKED**.
The completed train400 LoRA pilot already supplies preliminary workplan
evidence; a new run is justified only if a more conclusive full-data frozen
pretraining comparison is worth approximately 5-7 hours and 20-25 GB of new
artifacts.
