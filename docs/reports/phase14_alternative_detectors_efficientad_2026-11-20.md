# Phase 14 — Alternative detectors and EfficientAD

Date: 2026-11-20
Status: **COMPLETED — bounded single-seed evidence**

## Scope and historical audit

Phase 14 preserved the reference DINOv3 Full-MVR FCOS detector and evaluated
independent alternatives. Completed work was not repeated:

- the custom Frozen Full-MVR → 100-query DETR head had already completed four
  train5000 epochs and reached AP/AP75 `0.0019/0.0002` on val600;
- official DEIMv2-S COCO zero-shot had already reached AP/AP75/AR100
  `0.3408/0.3544/0.6016`, but selected its operating threshold on val600 and
  is therefore not a calibration-locked operational comparison;
- masked-background EfficientAD-S adaptation had already completed 20 epochs;
- deformable-convolution R-CNN requires DCN/MMCV CUDA operators, while common
  Deformable DETR implementations require custom multi-scale deformable
  attention kernels. Neither has a faithful local MPS training path. No
  approximation was presented as equivalent;
- RF-DETR uses DINOv2/PE-Core rather than DINOv3 and was not selected as a
  DINOv3 comparison. Standard DETR was not repeated after the existing custom
  head pilot.

RT-DETR-L was selected as the one new bounded detector because it supplies a
genuinely different, NMS-free query architecture with a locally verified MPS
forward/backward path. The implementation is Ultralytics RT-DETR-L with an
HGNetV2 backbone, hybrid encoder and 300 decoder queries. It is not DINOv3.
The original RT-DETR repository is Apache-2.0; the Ultralytics implementation
and assets retain their own distribution terms and require separate product
licensing review.

Primary references: [RT-DETR paper](https://arxiv.org/abs/2304.08069),
[official RT-DETR repository](https://github.com/lyuwenyu/RT-DETR),
[Ultralytics RT-DETR documentation](https://docs.ultralytics.com/models/rtdetr/),
[Deformable DETR paper](https://arxiv.org/abs/2010.04159), and the preserved
project reports for DEIMv2-S and Full-MVR DETR cited by the registry.

## RT-DETR-L protocol

- Official Ultralytics asset: `rtdetr-l.pt`, 63.4 MB, COCO pretrained.
- Asset SHA-256:
  `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f`.
- Adapted model: one person class, 32,808,131 trainable parameters, 109.9
  reported GFLOPs at 640 input.
- Data: exact nested ForestPersons train400 prefix (520 people), calibration200
  (252 people), val600 (749 people); zero filename overlap. Calibration and
  val are image-disjoint but not verified scene-disjoint.
- Schedule: 20 fixed epochs, batch 1, seed `20261012`, upstream-selected AdamW,
  final-epoch `last.pt` regardless of intermediate calibration metrics.
- Inference: native RT-DETR query decoding, confidence floor 0.001, at most 300
  detections and no added conventional NMS.
- Operating threshold: maximum calibration200 recall with FP/image <=0.425.
- MPS: `grid_sampler_2d_backward` used PyTorch's documented CPU fallback;
  finite smoke and all 8,000 optimizer steps completed.

The final checkpoint SHA-256 is
`2b039491df77dbaa2c142a369eda54e0d9ac0e6f3825922b0585fb16e277622a`.

## Detector results

### Controlled train400 comparison on val600

Both rows use the same train400 prefix, calibration200 and val600, fixed 20
epochs and final-epoch selection. Optimizers and preprocessing remain
architecture appropriate, so this is data/budget matched rather than identical
optimization.

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen DINOv3-S Full-MVR FCOS | 0.1735 | 0.5280 | 0.0547 | 0.3387 | 0.5461 | 0.2471 | 0.4471 | **0.3733** |
| RT-DETR-L | **0.4443** | **0.7861** | **0.4433** | **0.6423** | **0.7957** | **0.6149** | **0.7353** | 0.4617 |

Calibration selected RT-DETR threshold `0.26` at recall `0.7857` and `0.410`
FP/image. The unchanged threshold transferred to `0.4617` FP/image on val600,
exceeding the target. It was not retuned on val600. Frozen B400 met the
validation budget; RT-DETR supplied much stronger localization and recall but
imperfect FP calibration transfer.

### Localization and confidence diagnostics

The saved RT-DETR outputs are native top-300 decoded queries at confidence at
least 0.001; raw decoder outputs before upstream query selection were not
saved. The architecture is NMS-free, so there is no conventional NMS-loss
stage.

| Diagnostic | RT-DETR-L |
|---|---:|
| Pre-threshold IoU>=0.50 GT coverage | 714/749 (0.9533) |
| Pre-threshold IoU>=0.75 GT coverage | 517/749 (0.6903) |
| Operating IoU>=0.75 GT coverage | 399/749 (0.5327) |
| Pre-threshold R20 IoU>=0.75 coverage | 0.5115 |
| Pre-threshold R40 IoU>=0.75 coverage | 0.5529 |
| Score–best-IoU Spearman at operating point | 0.6554 |
| Matched-box median IoU | 0.8215 |
| Median center error | 6.41 px |
| Median predicted/GT width, height | 0.980 / 0.977 |

At the locked operating point there were 596 TP, 153 FN and 277 FP. Automated
grouping attributes unmatched predictions to 28 duplicate overlaps, 138 boxes
with best IoU 0.10–0.49, and 111 background boxes below IoU 0.10. Heavy
occlusion remains the main weakness: R20/R40 are below R70/R100
(`0.8808/0.9151`) and pre-threshold accurate-box coverage falls from 87.3% at
full visibility to 51.1% at visibility 20.

### Contextual, non-controlled references

| Model/protocol | Train data | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official DEIMv2-S COCO zero-shot, val-selected threshold | 0 FP images | 0.3408 | 0.3544 | 0.6016 | 0.5033 | 0.1782 | 0.4059 | 0.3700 |
| Custom Full-MVR DETR, 4 epochs | 5000 | 0.0019 | 0.0002 | 0.1332 | 0.0093 | 0.0057 | 0.0000 | 0.3867 |
| YOLO11s historical val600 | 5000 | 0.5541 | 0.5687 | 0.6339 | 0.9039 | 0.7701 | unavailable | 0.3467 |
| LoRA Full-MVR FCOS historical val600 | 5000 | 0.3587 | 0.2379 | 0.4704 | 0.8465 | 0.6667 | unavailable | 0.4167 |

These rows differ in training data, schedule and/or threshold selection and are
context only. The final matched holdout1200 benchmark remains YOLO/Frozen/LoRA
AP `0.5710/0.3628/0.3660` and AP75 `0.6247/0.2741/0.2657`; RT-DETR was not
evaluated on holdout1200.

## Compute

RT-DETR training took 4,121.9 seconds (68.7 minutes). Peak reported MPS
training memory was about 2.86 GiB. Canonical evaluation averaged 81.7 ms/image
(about 12.2 images/s, excluding dataset-wide startup), versus historical
DEIMv2-S steady 79.0 ms/image. CPU fallback makes training cost specific to
this M4 environment.

## EfficientAD

The completed method is a **masked-background EfficientAD adaptation**, not
standard EfficientAD. Annotation-dilated crops reduce known-person
contamination but do not prove normal crops are person-free. Its verified
val600 patch ranking remains:

| Method | Patch AUROC | Patch AP | R20 AUROC/AP | R40 AUROC/AP |
|---|---:|---:|---:|---:|
| RX RGB6 | 0.5787 | 0.0314 | 0.5499 / 0.0047 | 0.5871 / 0.0073 |
| Masked-background EfficientAD-S | 0.6018 | 0.0339 | 0.5915 / 0.0057 | 0.5824 / 0.0069 |
| DINOv3 patch-kNN | **0.8037** | **0.1338** | 0.7770 / 0.0216 | 0.7941 / 0.0339 |

Phase 14 added a calibration-locked proposal check without retraining.
Calibration200 maps were inferred with the frozen checkpoint and existing
val600 maps were reused. The fixed rule used 8-connected patch components,
NMS 0.50 and at most 100 proposals. No threshold under 0.425 FP/image recovered
a calibration person. The selected threshold produced zero val600 proposals:
AP/AP50/AP75/AR100/recall/R20/R40 and FP/image were all zero. The small patch
gain over RX therefore does not provide a usable person detector. Historical
patch-kNN proposalization also recovered zero additional GT and added 276 FP,
despite much stronger patch metrics.

EfficientAD calibration inference averaged 0.511 s/image and observed 4.10 GiB
MPS driver allocation. Its original val600 inference averaged 0.530 s/image.

## W&B and artifacts

- RT-DETR smoke: `ca7bixzc`.
- RT-DETR training: `vrcm8n1x`.
- RT-DETR locked evaluation: `jf4tv5xu`.
- EfficientAD proposalization: `b2o7miln`.
- Earlier proposalization `fpu1blcq` stopped on a missing optional pose key and
  is not a result run. The corrected accepted run is `b2o7miln`.

Every accepted run uploaded zero media and zero artifacts. Checkpoints,
predictions and images remain local under
`outputs/phase14_alternative_detectors_efficientad_20261120/`.

## Conclusions and follow-up

RT-DETR-L is the strongest bounded alternative in this phase: train400 AP75
and proposal coverage demonstrate substantially stronger localization than the
matched Frozen FCOS head. The remaining issue is calibration transfer and
low-visibility recall, not absence of plausible boxes. A future separately
approved experiment should replicate RT-DETR-L with multiple seeds and an
untouched scene-disjoint test before train5000 scale-up; val600 must not repair
the FP overshoot.

Deformable R-CNN/Deformable DETR remain external-hardware tasks unless a
faithful MPS implementation becomes available. DEIMv2 fine-tuning remains
license-gated. EfficientAD is retained as a completed anomaly baseline, not a
person detector or FCOS integration candidate.
