# ForestPersonsIR → AIResQ locked thermal transfer

YOLO11s found 76 of 2,643 annotated people. Frozen MVR and LoRA each found 20. All three source thresholds exceeded the 0.425 FP/image target. Even among saved candidates before operating-threshold filtering, YOLO covered only 123 people at IoU50, Frozen 25 and LoRA 31.

| Model | Threshold | AP | AP50 | AP75 | AR100 | Recall | Precision | F1 | FP/image | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thermal YOLO11s train1000 | .02 | .00722 | .00786 | .00720 | .02762 | .02876 | .01960 | .02331 | 1.9125 | 2567 |
| Frozen train1000 | .61 | .00715 | .00990 | .00990 | .00412 | .00757 | .00734 | .00745 | 1.3607 | 2623 |
| LoRA train3000 | .58 | .00267 | .00299 | .00297 | .00488 | .00757 | .00672 | .00712 | 1.4874 | 2623 |

## What transferred

YOLO retained the highest recall, AR100 and IoU75 candidate coverage. Frozen had the highest ranked AP75. With so few true positives, COCO's 101 recall levels make AP sensitive to the first correctly ranked boxes. The broad source-domain AP75 advantage of YOLO did not transfer. LoRA increased candidate coverage slightly over Frozen, with lower AP and higher FP/image. Their different source training sets preclude attributing the difference solely to adaptation.

Source test1376 AP was .61718/.36781/.37687 (YOLO/Frozen/LoRA). AIResQ retained 1.17%/1.95%/0.71% of those AP values. IoU75 candidate coverage dropped from .7939/.4667/.4997 on test1376 to .0261/.0034/.0038 on AIResQ. On source val600 it had been .9633/.7367/.7683. The aggregate transfer table provides both source references and differences for AP, AP50, AP75, AR100, recall and FP/image. Source visibility and pose results remain in the original thermal reports. The AIResQ label rows contain only the person category and box.

The earlier POP thermal test also showed low recall and excessive false positives. At source thresholds, POP recall was .1370/.0538/.0543, higher than AIResQ for every system. SARD used RGB footage and different checkpoints and favored DINOv3 on recall. Each benchmark measures transfer under different acquisition conditions.

## Size, errors and descriptive FROC

Median native box width/height were 8.66/11.26 pixels. Median normalized width/height were 1.025%/1.713% of the canvas. Of 1,782 people with maximum box side below 16 pixels, YOLO found six and both MVR systems found zero. Among 725 with maximum side 16–<32 pixels, counts were 38/1/0. Among 136 larger targets they were 32/19/20. Small size accounts for most misses by count. The data cannot isolate scale causally from sensor or environmental shift.

Among unmatched locked predictions, 3784/2680/2914 had best GT IoU below .10 (background), 17/24/40 had IoU .10–<.50 (localization), and 1/1/3 overlapped an already matched person at IoU ≥.50. These categories use released annotations.

| Model | .15 FP/image | .25 | .35 | .425 |
|---|---:|---:|---:|---:|
| YOLO | .0091/.0083 | .0106/.0091 | .0129/.0110 | .0144/.0121 |
| Frozen | .0045/.0015 | .0053/.0019 | .0061/.0023 | .0061/.0026 |
| LoRA | .0042/.0023 | .0053/.0030 | .0061/.0034 | .0061/.0034 |

Cells show IoU50/IoU75 recall using score ties and the 100 highest scored retained candidates per image. All six .425 comparisons achieved .42455 FP/image. These empirical curve points summarize the target data. The operational thresholds stayed fixed.

## Dataset integrity and uncertainty

The authorized archive from Johannes Büttner, published under CC BY 4.0, passed the published byte count, MD5 and ZIP member CRC checks. SHA-256 was 740a7acd587c3439243460995ee709e24dc08fefe7076aeb932221eba62302bb. All 1,988 JPEGs decoded and paired with explicit normalized center-format annotation files. Class 0 denotes person. There were 328 empty files, 642 multi-person frames and zero invalid boxes, orphan labels or duplicated box rows. All frames entered all three evaluations. [Official benchmark](https://zenodo.org/records/17405074) · [Dataset paper](https://www.nature.com/articles/s41597-026-07663-9)

The release contains thermal renderings stored as RGB JPEGs. 921 decoded at 640×512 and 1,067 at 1280×1024. We converted coordinates against each actual canvas and reused identity grayscale-to-RGB preprocessing. EXIF identifies three camera models and five dates. No released flight-level grouping was verified. The descriptive statistical branch therefore applies. There were zero exact decoded-image duplicates and 3,338 within-release pairs with 64-bit difference-hash distance ≤3. These are similarity flags, retained in evaluation. No exact archive-image bytes matched the 5,076 local ForestPersonsIR image files checked. Re-encoded or visually similar cross-dataset images are outside that exact-match check.

## Execution and artifacts

MPS inference ran sequentially at batch one. Wall times including system loading were 64.2/550.3/506.6 seconds (YOLO/Frozen/LoRA). Maximum sampled MPS driver allocations were 1.10/1.40/1.40 GiB. System swap in use was 7.31 GiB during an early sample, which includes other applications. Each journal contains every target image ID. Resume checks bind each journal to the archive, targets, checkpoint, runner and configuration.

The local output directory `outputs/phase16c2_airesq` contains the cumulative workbook, size and transfer plots, FROC plots and matched gallery. The gallery takes the first eligible image in sorted manifest order for each criterion. Green boxes show GT, magenta boxes show locked predictions. Original images, labels and prediction journals stay local.

Online W&B inference runs were [YOLO](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/30ql1z3c), [Frozen](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/uh9qw8jl) and [LoRA](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/zfmk26vj). Aggregate tables and the native recall chart were logged in [22g2dk3w](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/22g2dk3w). The local figures received visual inspection. Authenticated dashboard rendering remains unverified.
