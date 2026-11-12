# Detector-baseline closure audit before Fusion

Date: 2026-11-03
Status: **BASELINE PHASE CLOSED FOR LOCAL M4 SCOPE**

## Workplan scope

Davide's workplan asks for published ForestPersons detector baselines including
YOLOv11, Deformable R-CNN and DETR-family models. The paper's DINO row is the
DETR-family DINO detector, not a DINOv3 representation backbone. RX/EfficientAD
are anomaly baselines and are tracked separately.

## Complete status inventory

| Baseline | Project status | Local checkpoint | Local evaluation | Verdict |
|---|---|---|---|---|
| Pretrained YOLO11n/YOLO11s | Completed | Yes | val600 grid | Closed; superseded by fine-tuned YOLO11s |
| Fine-tuned YOLO11s train5000 | Completed, 47 epochs | Yes, 75.96 MB | val600 and common holdout1200 | Primary locally trained detector reference |
| Published YOLOv11 | Literature only | No paper checkpoint | Full official ForestPersons val/test values only | Do not label local YOLO11s as reproduction |
| Published DETR R50 | CUDA/MMDetection workflow prepared | No | None | Deferred; no local reproduction |
| Published DINO detector (detrex) | Literature only | No | None | Deferred; not DINOv3 |
| Published Deformable R-CNN R50-FPN/DCN | CUDA/MMDetection workflow prepared | No | None | Blocked on MPS custom DCN operators; defer |
| Published Faster R-CNN | Literature context only | No | None | Not a separate required local run |
| DINOv3 Full-MVR + custom DETR head | Completed bounded four-epoch pilot | Yes, 25.07 MB | calibration200 -> val600 | Local negative head experiment; not published DETR reproduction |
| Official DEIMv2-S COCO zero-shot | Completed | Yes, 39.39 MB | smoke4, val32 and val600 | Practical local DETR-family reference; zero-shot only |
| DEIMv2-S one-class fine-tuning | Gradient/timing smoke completed; train400 prepared | Official S weights local; no trained checkpoint | Two-image engineering evaluation only | Technically feasible but gated by non-commercial license/supervisor approval |
| DEIMv2-L | Feasibility only | No | None | No download permitted; not needed for closure |

No local DETR R50, Deformable Faster R-CNN, detrex-DINO or DEIMv2-L weights
were found. The prepared MMDetection configs preserve the intended published
architectures but require Linux/CUDA, MMDetection 2.x, MMCV custom operations
and external COCO-pretrained weights.

## Local results on the same val600 images

The following rows use the same 600 images, 749 visibility-labelled GT and the
same local COCO-style evaluator. AP/AR are directly comparable at the metric
level, but model training is not matched. Threshold-specific recall is less
comparable: YOLO's 0.05 point and DEIMv2's 0.175 point were selected from
val600 historically, while the custom DETR threshold was selected on
calibration200.

| Local model | ForestPersons training | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s train5000 | 5,000 images; end-to-end | 0.5541 | 0.8941 | 0.5687 | 0.6339 | 0.9039 | 0.7701 | 0.8765 | 0.3467 |
| DEIMv2-S official COCO zero-shot | None | 0.3408 | 0.5693 | 0.3544 | 0.6016 | 0.5033 | 0.1782 | 0.4059 | 0.3700 |
| Full-MVR DETR-head four-epoch pilot | 5,000 cached-feature images; fresh head | 0.0019 | 0.0085 | 0.0002 | 0.1332 | 0.0093 | 0.0057 | 0.0000 | 0.3867 |

DEIMv2-S has useful zero-shot localization/AR but poor heavy-occlusion recall
and domain calibration. It is not a substitute for a ForestPersons-trained
DETR baseline. The custom MVR-DETR pilot learned finite losses but failed every
continuation criterion and is a head-ablation result, not a reproduction.

## Published ForestPersons context: not project reproductions

Published Table 3 uses the full official training and validation/test splits,
different schedules and mostly MMDetection/detrex implementations. Values are
percentages.

| Published model | Val AP | AP50 | AP75 | AR | Test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv11 | 65.3 | 95.4 | 76.6 | 71.5 | 65.6 | 93.4 | 75.6 | 71.7 |
| Faster R-CNN | 64.2 | 95.6 | 76.5 | 69.6 | 64.4 | 92.7 | 75.4 | 70.0 |
| Deformable R-CNN | 65.0 | 94.7 | 78.5 | 70.0 | 66.3 | 93.4 | 77.5 | 71.3 |
| DETR | 55.3 | 93.0 | 59.9 | 68.0 | 53.9 | 88.7 | 59.4 | 67.9 |
| DINO detector | 59.9 | 91.7 | 69.1 | 70.1 | 65.3 | 94.0 | 76.2 | 77.7 |

The project's YOLO11s uses the `s` variant, train5000 and 47 epochs; the paper
uses YOLOv11 nano, full data and 100 epochs. None of the local rows should be
presented as reproduction of this table.

## What can run without additional training

- YOLO11s train5000: checkpoint and saved predictions already cover val600 and
  holdout1200; additional inference would repeat completed work.
- DEIMv2-S: official checkpoint and MPS adapter are local; val600 zero-shot is
  already complete. Running holdout1200 would add cost without resolving the
  absence of in-domain training or independent model selection.
- Custom MVR-DETR: checkpoint and val600 predictions are complete; result is
  already NO-GO for automatic scaling.

Therefore no useful read-only detector benchmark remains. The missing
published DETR/DCN models cannot be evaluated because their checkpoints and
faithful MPS implementations are absent.

## Remaining blockers

1. **DETR R50 and detrex-DINO:** no ForestPersons-trained checkpoint; prepared
   MMDetection/detrex workflows require a CUDA Linux environment and downloads.
2. **Deformable R-CNN:** no checkpoint; MMCV DCN compiled operators are not
   supported faithfully on Apple MPS.
3. **DEIMv2-S train400:** technically ready through exact CPU fallback, but the
   non-commercial license requires explicit supervisor/company authorization.
   It would be an adaptation experiment, not reproduction of the paper's DETR
   row.
4. **DEIMv2-L:** no local weights and no need to download merely to close the
   baseline phase.

## Closure recommendation

**Close the detector-baseline phase and proceed to Fusion.** Carry forward:

- fine-tuned YOLO11s as the strongest locally trained conventional detector;
- official DEIMv2-S zero-shot as the practical local DETR-family reference;
- published DETR/DINO/Deformable R-CNN numbers strictly as literature context;
- the custom Full-MVR DETR pilot as a documented negative experiment.

Defer faithful DETR R50, detrex-DINO and Deformable R-CNN reproduction until a
CUDA Linux machine, exact checkpoint/config provenance and full-data protocol
are explicitly available. No bounded MPS experiment can remove those
confounders. DEIMv2-S train400 is the only technically useful future detector
pilot, but it should not block Fusion and must remain gated by license approval.
