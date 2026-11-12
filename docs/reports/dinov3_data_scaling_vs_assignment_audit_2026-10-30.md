# ForestPersons detector consolidation and data-scaling audit

Date: 2026-10-30
Status: **COMPLETED — AUDIT ONLY**

## Scope and verified checkpoints

The strongest verified local artifacts are:

- YOLO11s fine-tuned checkpoint: `outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt`.
- Frozen Full-MVR FCOS, 20-epoch train5000: `outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`.
- LoRA Full-MVR FCOS continuation: `outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt`.
- Matched label-efficiency train5000 checkpoint: `outputs/dinov3_mvr/label_efficiency/train5000_mvr_e20_seed20261012_nested20261023/dinov3_head.pt`.

The first three files exist and load under their documented pipelines. The
label-efficiency train5000 run is a separate fresh-initialization/order study,
not a replacement for the strongest Full-MVR checkpoint.

## Comparable val600 results

These rows use the selected 600-image/749-person ForestPersons pilot, not the
official full validation split. Threshold-specific recall uses exploratory
operating points; AP and AR are threshold-independent COCO-style summaries.

| Model | Training protocol | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | train5000, 47 epochs, image 640 | 0.5541 | 0.8941 | 0.5687 | 0.6339 | 0.9039 | 0.7701 | 0.8765 | 0.3467 |
| Frozen Full-MVR FCOS | train5000, 20 epochs, short 672 | 0.3623 | 0.8162 | 0.2675 | 0.4900 | 0.8278 | 0.6092 | 0.8118 | 0.3867 |
| LoRA Full-MVR FCOS | train5000 continuation, 2 epochs, short 672 | 0.3652 | 0.8144 | 0.2722 | 0.4873 | 0.8531 | 0.6552 | 0.8235 | 0.4000 |

The MVR rows are selected-val600 pilot results and their thresholds were not
independently calibrated. YOLO uses a different detector, image size and
training schedule. The LoRA row is a continuation rather than a matched
scratch-to-finish comparison. These facts prevent a claim that the models are
fully equivalent benchmarks.

The matched label-efficiency train5000 arm, which is useful for scaling trends,
obtained AP 0.3353, AP50 0.7756, AP75 0.2169 and AR@100 0.4780. It should not
replace the stronger 0.3623 Full-MVR row because its report documents an
initialization/order effect.

## Localization and previous assignment alternative

The localization audit found Frozen Full-MVR post-NMS IoU>=0.75 coverage of
323/749, compared with 501/749 for YOLO11s; raw Full-MVR coverage was 527/749.
The AP50-to-AP75 gap, scale errors in 43/45 strict failures, and weak MVR
score-IoU correlation identify localization and ranking as the main gap.

The proposed four-nearest-cell/central-top4 regression-and-centerness
supervision pilot was already executed. It reduced AP75 0.2254 to 0.2012,
AR@100 0.4810 to 0.4650, IoU75 coverage 316 to 298, and R20 0.6034 to 0.5690;
its actual FP/image was 0.4567. It is **NO-GO** and should not be repeated.

The short-side 1008 resolution pilot was also completed and was NO-GO: AP75
0.2656 at 672 versus 0.1346 at 1008, with valid-budget R20 0.6207 versus
0.4655. It does not justify resolution scaling.

## Published-benchmark alignment

The ForestPersons paper reports full official split results (train 67,686,
validation 18,243, test 10,553) with AP/AR over COCO IoUs. Its YOLOv11 row is
not the project's YOLO11s train5000 run: architecture variant, full-data
training, schedule and split differ. The paper's DINO detector is a DETR-family
detector, not a DINOv3 backbone. Therefore the published table is literature
context, not a directly comparable project benchmark.

## Current data availability and scaling feasibility

The official annotation files are present. The local image inventory contains
7,216 images: all 5,000 train5000 images and the retained validation subsets.
Manifest verification found:

| Resource | Images in manifest | Present locally |
|---|---:|---:|
| train400 | 400 | 400 |
| train5000 | 5,000 | 5,000 |
| val600 | 600 | 600 |
| calibration200 | 200 | 200 |
| independent holdout1200 | 1,200 | 1,200 |
| scene-disjoint216 | 216 | 216 |
| official all-image manifest | 96,292 | 7,216 |

The current disk has approximately 82 GiB free. The official manifest therefore
does not provide locally usable extra train images; 89,076 manifest images are
absent. No train10k or train20k experiment can start without downloading and
verifying additional official training images.

Observed short-side-672 storage and speed:

- 5,000 final-layer cache: about 11 GiB; intermediate Full-MVR cache: about
  32 GiB.
- Feature extraction: about 0.46 s/image for final features and 0.65 s/image
  for intermediate MVR features.
- 20-epoch Full-MVR head training: 5,000 images took about 2 h 15 m in the
  label-efficiency study; this is approximately linear in images at fixed
  epochs.

Estimated incremental requirements, before temporary files and safety margin:

| Training set | Additional images needed | Approx. image storage | Approx. total final+MVR cache | Approx. 20-epoch head training |
|---|---:|---:|---:|---:|
| 10,000 | 5,000 | 4.8 GiB total images | 86 GiB | 4.5 h |
| 20,000 | 15,000 | 9.7 GiB total images | 172 GiB | 9 h |

These estimates use current 5,000-image scaling and exclude validation caches,
temporary extraction space and duplicate experiment outputs. With 82 GiB free,
10k is marginal/impractical while retaining current caches; 20k is infeasible
on the present volume without an approved storage change.

Visibility balance is feasible at the manifest level because train5000 already
uses 1,250 images per visibility target, but additional images are not
independent scenes by default. The label-efficiency report found train1000
already covers all 258 sequence folders, so 10k/20k would mainly add denser
within-sequence supervision. Sequence-aware sampling and leakage checks are
required.

## Recommendation

**Recommend one next experiment: a scene/sequence-audited Full-MVR train10k
20-epoch scaling study at short-side 672**, after obtaining and verifying 5,000
additional official training images and an approved storage location. Keep the
same architecture, initialization, optimizer, assignment, calibration protocol
and scene-disjoint evaluation. Do not repeat central-top4.

Predeclared GO criteria versus the matched train5000 control:

- AP75 increase at least 0.03 and AR@100 increase at least 0.02;
- R20 increase at least 0.03 and R40 not decrease by more than 0.02;
- actual FP/image <=0.425 at calibration-locked operating point;
- no train/evaluation or sequence leakage; and
- gains reproduced on at least one independent scene-disjoint split or with a
  second seed before claiming generalization.

The recommendation is scientifically supported by the monotonic nested-study
trend (train100→400→1000→5000 improved AP, AP75, AR@100 and R20), but execution
is currently blocked by missing images and storage capacity. No download or
training was performed in this audit.
