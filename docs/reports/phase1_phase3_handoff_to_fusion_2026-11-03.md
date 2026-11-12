# LogXY Phases 1-3 Handoff to Fusion

Date: 2026-11-03
Status: **CONSOLIDATED - NO NEW TRAINING OR INFERENCE**

## 1. Workplan scope and status

Davide's internship workplan defines three pre-Fusion stages: dataset curation
and visibility-aware evaluation; published detector and anomaly baselines; and
DINOv3 heads/backbone adaptation, including web-versus-satellite pretraining.
Fusion then covers feature aggregation across views/time and paired RGB-thermal
data, with AOS integral images as a comparison representation.

The registry contains 82 Phase 1-3 rows. Phase 1 has four completed rows. Phase
2 has seven executed experiments plus one completed audit, three historical
prepared workflows, and one blocked feasibility item. Phase 3 contains 55
completed experiments, one completed audit, one completed smoke with a resource
blocker, one superseded interrupted run, six historical prepared rows, and two
feasibility/blocker rows. Several early `prepared` rows were subsequently
executed under later registry entries; they are not outstanding experiments.

## 2. Completed work by research area

| Area | Completed evidence and conclusion |
|---|---|
| Dataset and evaluation | Official ForestPersons COCO annotations validated; image-ID-safe loading fixed; train5000, val600, calibration200, holdout1200 and scene216 manifests established; leakage and coordinate-scaling checks completed; canonical COCO AP/AR plus IoU-0.50 one-to-one recall/FP evaluation verified. Local work remains pilot-scale rather than the paper's full official benchmark. |
| Conventional detector baselines | YOLO11n smoke and YOLO11n/YOLO11s pretrained grid completed; YOLO11s was fine-tuned for 47 epochs on train5000 and is the strongest local detector. Official DEIMv2-S COCO zero-shot evaluation completed. Published DETR R50, detrex-DINO and Deformable R-CNN were not locally reproduced. |
| Initial DINOv3 heads | Linear/center-patch, grid/focal and FCOS progressions completed, followed by frozen and rank-4 q/v LoRA FCOS train400/train5000 studies. FCOS supplied the first competitive DINOv3 detector; the linear head was inadequate. |
| Multi-level/multi-resolution representation | Final-layer, native multi-layer and Full-MVR readouts were trained for 20 epochs with frozen ViT-S/16 features. Full MVR produced the decisive readout gain: val600 AP/AP75/AR@100 0.3623/0.2675/0.4900 versus 0.3267/0.2022/0.4550 for the final layer. The gain came mainly from fine/native/coarse spatial context, not native intermediate layers alone. Nested 100/400/1000/5000 label-efficiency runs improved monotonically but used one seed and unequal optimizer-step budgets. |
| Frozen versus LoRA Full MVR | A matched two-epoch continuation was completed. LoRA changed all q/v adapter tensors and modestly improved val600 AP/AP75/R20, but used one seed and substantially more training memory/time. The later matched holdout1200 consolidation gives the final controlled model comparison below. |
| Localization and confidence studies | Extensive candidate/error audits separated missing coverage, box-scale error, ranking/top-k and NMS losses. FPN, stride-8, short-side 1008, GIoU, CIoU, pure DFL, central-top4 regression supervision, global box scaling, decoupled FCOS, YOLO-style DFL head, quality branches and bounded DETR head all failed their acceptance criteria. IoU-supervised centerness improved ranking/AP75 on val600 but exceeded the locked FP budget. The RoI refiner improved AP75 in a pilot but did not add enough recall to justify scaling. Deformable regression was blocked because torchvision backward is unsupported on MPS. |
| Anomaly detection | RX completed at patch AUROC/AP 0.5787/0.0314. DINOv3 patch-kNN reached 0.8037/0.1338, but connected-component proposalization recovered zero additional people and added 276 false positives on holdout1200. These are patch anomaly metrics, not detector AP. EfficientAD has no trained model or numerical result. |
| Web versus satellite pretraining | Architecture-matched official ViT-L/16 web and SAT-493M weights passed MPS forward/backward and matched train400 short-336 LoRA-FCOS pilots. Web outperformed satellite (AP 0.1409 versus 0.0656; AP75 0.0332 versus 0.0085). This is a reduced-resolution, small-data pilot. No official satellite ViT-S/16 exists, so direct replacement in the current ViT-S Full-MVR detector is invalid. |
| Efficiency studies | Hybrid MVR ANN2SNN and DTSS studies were completed. Accuracy recovered with more timesteps, but dense MPS simulation was slower than ANN and did not establish energy savings. These results do not alter the detector benchmark. |
| Cross-dataset preparation | Weitefeld annotation review, SARD zero-shot transfer, AOS geometry audits and AOS integral-image multimodal pilots completed. They expose data/geometry limitations rather than a replacement ForestPersons benchmark. |

## 3. Final matched ForestPersons detector benchmark

The common holdout1200 contains 1,200 images and 1,461 GT people. It has no
exact-image overlap with train5000, calibration200 or val600, but its 50
sequence folders overlap protected manifests and it has been inspected in
earlier studies. It is therefore a matched retrospective image-disjoint
benchmark, not a fresh scene-independent test. Thresholds were locked from
calibration-only choices and all displayed points satisfy FP/image <=0.425.

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | R70 | R100 | FP/image | IoU>=0.75 coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s train5000 | **0.5710** | **0.9027** | **0.6247** | **0.6373** | **0.9062** | **0.7859** | **0.8818** | **0.9475** | 0.9843 | **0.3367** | **1012/1461** |
| Frozen Full MVR-FCOS | 0.3628 | 0.8133 | **0.2741** | 0.4823 | 0.8371 | 0.6305 | 0.7758 | **0.9067** | **0.9866** | 0.3750 | **657/1461** |
| LoRA Full MVR-FCOS | **0.3660** | **0.8199** | 0.2657 | **0.4838** | **0.8392** | **0.6452** | **0.7818** | 0.9038 | 0.9799 | 0.3933 | 648/1461 |

LoRA Full MVR is the strongest validated DINOv3 arm by AP, AR, overall recall,
R20 and R40. Frozen Full MVR remains stronger in AP75 and IoU>=0.75 coverage.
The LoRA advantage is consequently small and not a general localization gain.
YOLO11s remains decisively stronger: relative to LoRA MVR it has +0.2050 AP,
+0.3590 AP75, +0.0670 recall, +0.1407 R20, and lower FP/image. The dominant
remaining DINOv3 gap is high-IoU localization, especially for visibility 20/40.

Historical val600, paper full-split, SARD, AOS and anomaly results are excluded
from this table because their images, training conditions or metric semantics
differ. The paper's DINO detector is DETR-family DINO, not a DINOv3 backbone.

## 4. Negative findings that should remain closed

- Naive YOLO/DINO union, NMS and WBF lowered AP/AR; Selective Fusion B is an
  optional recall mode, not a stronger standalone detector.
- Equal multi-view feature averaging damaged ForestPersons recall; selective
  and learned gates restored single-view behavior but demonstrated no reliable
  new information.
- FPN, stride-8, higher resolution, alternate IoU losses, DFL, selective
  assignment, global scale correction, decoupled towers and custom DETR did
  not meet AP75/AR/FP-budget gates.
- Patch-kNN proposalization did not complement the detector at a controlled
  false-positive budget.
- AOS RGB/thermal mean and thermal-weighted feature fusion did not outperform
  thermal-only on the small official integral-image test representation.
- Hybrid ANN2SNN and DTSS did not demonstrate a favorable accuracy-latency
  trade-off on Mac MPS.

## 5. Prepared, blocked and deferred work

| Status | Item | Exact limitation |
|---|---|---|
| Prepared, not executed | Masked-background EfficientAD adaptation | Requires supervisor approval for the adapted protocol, a separate dependency environment, and official teacher weights. It must not be called standard EfficientAD because crops are not guaranteed person-free. |
| Prepared, not executed | Longer multi-seed Frozen/LoRA MVR replication | Scientifically useful but expensive; current evidence is one-seed/two-epoch continuation and does not block Fusion. |
| Preliminary only | Web versus satellite DINOv3 | Only the architecture-matched ViT-L train400 short-336 pilot is complete. A frozen final-layer ViT-L train5000 comparison is possible but unexecuted; a ViT-S satellite swap is impossible because no official SAT ViT-S exists. |
| Prepared/deferred | Published DETR R50 and Deformable R-CNN | No local ForestPersons checkpoints; faithful workflows require Linux/CUDA, MMDetection/MMCV or detrex and custom operators unavailable on Apple MPS. The local custom DETR pilot is not a published-model reproduction. |
| License-gated | DEIMv2-S train400 fine-tuning | Engineering smoke succeeded, but company-internship use requires confirmation under the non-commercial license. |
| External-data blocker | WiSARD and RGBTDronePerson | No local images, labels, pair manifests, calibration, split metadata or verified terms. |
| Geometry blocker | AOS raw views | Missing terrain/DEM or focal surface, exact virtual-camera/integration configuration, and original 3D person contours/raw annotations. |
| Deferred | Full official ForestPersons training, DINO-WM temporal modeling, edge deployment | Outside the bounded local pilot scope or lacking verified tracks/hardware evidence. |
| Superseded | Interrupted linear-head run and early prepared FPN/stride-8/ANN2SNN rows | Later clean runs or explicit negative experiments exist; do not restart them. |

## 6. AOS provenance and what it supports

The downloaded AOS integral release contains 19,224 PNGs: 9,612 RGB and 9,612
thermal **renderings**. RGB/thermal files have matching stems, 512x512 shared
virtual coordinates and byte-identical normalized YOLO labels. These are not
9,612 independent observations. Rotation, focal-plane, tilt and AHE variants
repeat the same underlying scenes and people.

The canonical no-AHE `rot000_fpH0.00_rx0.0_ry0.0` selection contains one
paired RGB/thermal product for each of 18 independent scene products: 7 TRAIN,
1 VALID and 10 TEST, with 99 people total (37/5/57). Split provenance is the
official scene-folder partition. The 10 TEST scenes therefore provide a valid
small paired test, but one validation scene and 18 total independent products
cannot support a broad statistical claim or a large fusion search.

Available AOS experiments can be reproduced immediately: RGB-only,
thermal-only, equal-mean and fixed thermal-weighted frozen-feature heads in the
integral coordinate frame. They are already complete. Thermal-only was best on
TEST (AP 0.2628, AP50 0.7390, AR@100 0.3632, recall 0.4561 at 0.20 FP/image);
mean and alpha-0.90 fusion were lower. Repeating or tuning more weights on the
single validation scene would not produce meaningful new evidence.

Raw-view multi-view/thermal fusion is not immediately executable because its
person labels cannot be projected scientifically without the missing geometry.
WiSARD/RGBTDronePerson fusion is not executable until the official data and
terms are obtained and audited.

## 7. Prioritized Fusion experiment

The next scientifically useful Fusion experiment is a **paired WiSARD
RGB-only versus thermal-only versus simple feature-mean baseline**, conditional
on approved official access and a successful ingestion audit. It should use:

1. authoritative RGB/thermal pair IDs or timestamps and verified registration;
2. exhaustive person boxes in a declared shared/modality coordinate frame;
3. scene/sequence-disjoint TRAIN/VALID/TEST partitions;
4. a shared frozen DINOv3 encoder, identically initialized lightweight heads,
   and matched data/optimizer budgets;
5. validation-only threshold and fusion selection, followed by one locked test;
6. AP/AP50/AP75, AR@100, recall, R20/R40 where labels permit, FP/image,
   RGB-only/thermal-only/fusion-exclusive GT, latency and memory.

GO requires fusion to improve AP or AR@100 and paired recall over the stronger
single modality while respecting FP/image <=0.425, with no material
low-visibility regression. The dataset audit must first establish enough
independent test scenes for paired uncertainty; the current local files provide
no basis for estimating that sample size. If WiSARD access is unavailable, the
existing AOS result should remain a feasibility result and Fusion should be
reported as data-limited rather than optimized further.

## 8. Supervisor-facing summary

Phases 1-3 produced a reproducible pilot pipeline, verified ForestPersons
subsets and evaluation, a strong YOLO11s baseline, several DINOv3 FCOS/MVR/LoRA
models, exhaustive localization studies, RX and patch-kNN anomaly baselines,
and an architecture-controlled web/satellite ViT-L pilot. YOLO11s remains the
best detector. LoRA Full MVR is the best DINOv3 model by AP and low-visibility
recall, but Frozen MVR has slightly better AP75; neither closes YOLO's
localization gap. Most targeted head/loss/assignment modifications were
well-controlled negative results and should not be reopened.

The transition to Fusion is technically ready but data-limited. AOS verifies
the RGB/thermal pipeline only on 18 independent integral-image scene products,
where thermal-only already beat tested fusion. Raw AOS needs author geometry;
WiSARD/RGBTDronePerson are absent locally. The next defensible step is therefore
to secure and audit an official paired wilderness RGB-thermal dataset, then run
one simple three-arm baseline before introducing attention or temporal fusion.
