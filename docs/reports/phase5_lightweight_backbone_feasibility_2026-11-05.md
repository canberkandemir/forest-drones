# Phase 5 Lightweight Backbone Feasibility Study

**Date:** 2026-11-05
**Status:** **COMPLETED — recommend one reduced-depth DINOv3 pilot**

## Scope

This study used existing local weights and FP32 MPS only. It did not train a
detector, evaluate incompatible features as detections, retry FP16, or modify
any checkpoint. The established reference remains DINOv3 ViT-S/16 with 12
blocks, 384 channels and patch stride 16. Full-MVR consumes normalized features
from blocks 3/6/9/12 and requires four 384-channel grids.

The completed profiler measured DINOv3 at 403.21 ms of the 436.87 ms Forest
pipeline and 211.34 ms of the 241.56 ms thermal pipeline. The new measurements
below are isolated one-image backbone-only comparisons and must not be read as
confirmed end-to-end FPS.

## Local model inventory

| Candidate | Local weights | Parameters / structure | Feature geometry | Direct Full-MVR compatibility |
|---|---|---|---|---|
| DINOv3 ViT-S/16 web | yes, 86.4 MB checkpoint | 21.60M; 12 blocks; 384 dim | stride 16 | yes; current reference |
| Truncated ViT-S/16 | derived from the same local checkpoint | 5.62M / 10.95M / 16.27M at depth 3/6/9 | unchanged 384-dim stride-16 grid | no for trained checkpoint; blocks/layer count differ |
| DINOv3 ViT-L/16 web or satellite | yes, 1.213 GB each | 24 blocks; 1024 dim | stride 16 | no; larger and slower, not lightweight |
| YOLO11n COCO model | yes | 2.624M full model; 1.365M layers 0–10 | strides 8/16/32; 128/128/256 channels | no; different dimensions and semantics |
| Existing stride-8 CNN detail branch | code/checkpoints exist | about 0.62M trainable detail/fusion/head parameters | genuine stride 8 | requires DINO context; not a standalone semantic replacement |

No local pretrained MobileNet, EfficientNet, ConvNeXt-Tiny, or smaller DINOv3
checkpoint was found. The local DEIMv2 DINOv3-S encoder is the same size class,
not a smaller backbone. ViT-L was excluded from timing because it contradicts
the efficiency objective.

## Reduced-depth DINOv3 measurements

Each depth ran in a fresh process. The model was loaded on CPU, truncated, and
only retained blocks were moved to MPS. Three warm-ups and 12 synchronized
FP32 forwards were used. All outputs were finite and retained the expected
patch grid.

### Forest input: 1200x672, 75x42 = 3,150 patches

| Depth | Parameters | Median / p95 | Latency reduction | Peak MPS driver memory | Output |
|---:|---:|---:|---:|---:|---|
| 3 | 5.62M | 101.72 / 102.40 ms | 74.3% | 1.565 GiB | 3150x384 |
| 6 | 10.95M | 199.20 / 201.74 ms | 49.6% | 1.604 GiB | 3150x384 |
| 9 | 16.27M | 297.36 / 298.89 ms | **24.8%** | 1.604 GiB | 3150x384 |
| 12 | 21.60M | 395.53 / 397.15 ms | reference | 1.612 GiB | 3150x384 |

### Thermal input: 832x672, 52x42 = 2,184 patches

| Depth | Parameters | Median / p95 | Latency reduction | Peak MPS driver memory | Output |
|---:|---:|---:|---:|---:|---|
| 3 | 5.62M | 53.82 / 55.08 ms | 74.2% | 1.303 GiB | 2184x384 |
| 6 | 10.95M | 108.13 / 115.12 ms | 48.1% | 1.335 GiB | 2184x384 |
| 9 | 16.27M | 158.57 / 160.66 ms | **23.9%** | 1.343 GiB | 2184x384 |
| 12 | 21.60M | 208.23 / 211.42 ms | reference | 1.382 GiB | 2184x384 |

The near-linear latency reduction is measured. The modest 0.5–5.7% driver
memory reduction is also measured: at these large token grids, activations and
MPS workspace dominate the saved parameter storage. Truncation therefore
offers a credible speed benefit but not a demonstrated major memory benefit.

Depth 9 is shape-compatible with FCOS input projection but not semantically or
checkpoint compatible with the trained Full-MVR readout: it cannot provide the
existing four distinct block 3/6/9/12 inputs. A new three-level readout and
retrained detection head are required. Prior `mvr_native` results do not test
early exit; they executed all 12 blocks and showed that native intermediate
features alone add little, while Full-MVR spatial context supplies most of the
AP75 gain.

## Local lightweight CNN/hybrid smoke

The locally available YOLO11n backbone ran successfully on MPS in FP32 at
1216x672. Layers 0–10 contain 1.365M parameters and produced stride-8
128x84x152, stride-16 128x42x76 and stride-32 256x21x38 features. Median
backbone time was 7.16 ms over 12 measured forwards. This is a feasibility
measurement in the separate YOLO environment, not a matched timing comparison:
the input width, architecture, pretraining objective and output semantics
differ. It cannot reuse the 384-channel Full-MVR or FCOS checkpoints.

The existing ForestPersons stride-8 CNN + MVR pilot was NO-GO, while the
thermal CNN-only arm was weaker than CNN + MVR. Those results argue against
simply deleting semantic context and using the existing small CNN alone.

## Distillation feasibility

DINOv3 can act as a frozen teacher. Suitable teacher signals are normalized
block 3/6/9/12 grids, the 384-channel Full-MVR output, FCOS classification and
centerness logits, and continuous L/T/R/B predictions. A practical student is
the local YOLO11n backbone or a similarly small stride-8/16/32 CNN with learned
1x1 projections.

A bounded distillation design would use cosine or normalized MSE feature loss
at stride 16, optional projected multi-scale feature loss, and detection-logit
and box losses alongside the unchanged GT detection losses. Forest train5000
and thermal train4685 are sufficient for a pilot. For thermal, the student
must preserve stride-8 detail; distilling only the stride-16 teacher risks
discarding the tiny-object signal.

Risks are substantial: the teacher is weaker than YOLO11s in ForestPersons
localization, the thermal teacher still has low absolute recall, feature
dimensions require learned adapters, and distillation requires new training
and checkpoints. It is promising for a later efficiency phase, but it is more
complex and less isolated than early exit.

## Ranked options

1. **Reduced-depth DINOv3 at block 9:** measured 24% backbone speed reduction,
   same stride/dimension, moderate retraining requirement. Best next step.
2. **Teacher-student distillation to a YOLO11n-scale backbone:** much larger
   potential speed reduction, but new adapters, losses and full training.
3. **Supported-backend INT8 study:** potentially useful, but no validated MPS
   INT8 path exists and CPU execution changes the deployment comparison.
4. **Retain the current FP32 model:** safest accuracy option if depth 9 fails.

Depth 6 is not the first recommendation despite its 48–50% speed reduction:
it removes half the semantic stack and cannot provide block-9/12 context.

## Recommended next experiment

Run one matched **depth-9 DINOv3 MVR-3 pilot** on ForestPersons before thermal:

- frozen common ViT-S weights;
- control: depth 12 with blocks 3/6/9/12 and four-level Full-MVR;
- candidate: depth 9 with blocks 3/6/9 and a three-level Full-MVR readout;
- fresh deterministic matched readout/FCOS initialization, Smooth L1 and the
  established all-cell assignment;
- train5000, two epochs, identical image order and optimizer-step budget;
- calibration200 threshold selection and val600 development evaluation;
- no large persistent cache: extract frozen features online or use a bounded
  temporary cache with explicit cleanup approval.

GO requires at least 20% measured backbone and 15% end-to-end latency reduction,
FP/image <=0.425, AP/AP75/recall loss no greater than 0.01 absolute, and R20/R40
loss no greater than 0.02. Only after a Forest GO should the same depth-9
context be tested with the fixed thermal stride-8 detail branch.

Based on the existing two-epoch online Frozen continuation, expected MPS time
is roughly 1.1–1.4 hours per arm, run sequentially; peak memory should remain
within the previous 2.33 GiB frozen-training observation. These are planning
estimates, not measurements of the proposed run.

## Artifacts

- Reproducible profiler: `scripts/profile_lightweight_backbone_feasibility.py`
- Focused tests: `tests/test_lightweight_backbone_feasibility.py`
- Authoritative measurements:
  `outputs/phase5/lightweight_backbone_feasibility_20261105_v2/`
- Superseded memory-diagnostic pass:
  `outputs/phase5/lightweight_backbone_feasibility_20261105/`
