# ForestPersonsIR bounded thermal-only baseline

Date: 2026-11-10
Status: **COMPLETED — NO-GO after locked independent test**

## Scope and authorization

The user reported that intended-use authorization for the LogXY research was
confirmed on 2026-11-10. This clears the earlier project gate for this bounded
experiment; written authorization was not independently verified. The dataset
remains subject to its ETRI/CC BY-NC-SA terms and must not be redistributed.

The experiment used repository revision
`19ae63eadbaabf83e72ac499be3f9fb554f287a1`. Only the selected thermal images
and official annotations were acquired. No RGB data or RGB–IR correspondence
was assumed.

## Dataset preparation

The deterministic split is sequence-disjoint by the verified directory IDs:

| Split | Sequence(s) | Images | Person boxes |
|---|---:|---:|---:|
| Train | 060 | 400 | 1,109 |
| Calibration | 056 | 100 | 191 |
| Validation | 052, 073, 077 | 600 | 600 |

All 1,100 images are readable 640×480, 8-bit intensity images stored as
three equal channels. Observed intensity range was 6–255. There were no exact
duplicate images across the selected splits, unequal-channel images,
out-of-bounds selected boxes, face annotations, or non-positive selected
boxes. The cleaning code nevertheless excludes undeclared `face` annotations
and non-positive boxes with an audit trail. Sequence separation is verified;
physical scene independence beyond the available sequence identifiers is not.

Validation contains 213/303/35/49 GT at visibility 20/40/70/100 and 231/369
lying/standing people. No sitting examples exist in this accessible thermal
subset. Dataset audit:
`$LOGXY_ARTIFACT_ROOT/data/forestpersons_ir/pilot_400_100_600_20261110/audit.json`.

## Protocol

Thermal intensity was decoded without enhancement and repeated to three
channels, followed by each RGB-trained model's native preprocessing. AP is
COCO AP; operating metrics use one-to-one IoU 0.50 matching. Confidence was
selected on calibration100 only, using the highest-recall point with
FP/image ≤0.425, and then locked for val600. W&B online initialization was
fail-closed and uploaded metrics/configuration only (zero media/artifacts).

## Results

### Locked val600 benchmark

| Model | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/img | R20 | R40 | R70 | R100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s RGB zero-shot | 0.6265 | 0.9571 | 0.7775 | 0.6935 | 0.9750 | 0.5636 | **0.7550** | 0.9812 | 0.9901 | 0.8286 | 0.9592 |
| Frozen DINOv3 Full-MVR RGB zero-shot | 0.2438 | 0.6634 | 0.0952 | 0.4038 | 0.7883 | 0.6987 | 0.3400 | 0.8216 | 0.7987 | 0.5429 | 0.7551 |
| DINOv3 Full-MVR head adapted, train400/2 epochs | 0.4783 | 0.9406 | 0.3799 | 0.5813 | **0.9817** | 0.7131 | **0.3950** | **0.9953** | **0.9967** | 0.8571 | 0.9184 |

YOLO's threshold 0.01 met the calibration budget (0.340 FP/image) but
transferred to 0.755 FP/image on the different validation sequences. Its AP
remains a valid threshold-independent ranking metric, but its locked operating
point fails the deployment budget. DINO zero-shot used threshold 0.63; the
adapted head used threshold 0.60. Both DINO operating points stayed within the
locked budget on val600.

The two-epoch adaptation improved DINO AP by +0.2345, AP75 by +0.2846,
AR@100 by +0.1775, recall by +0.1933, R20 by +0.1737, and R40 by +0.1980 over
its zero-shot checkpoint. This is a thermal in-domain head adaptation, not a
new backbone and not a controlled improvement over the historical RGB
benchmark.

### Pose and runtime

| Model | Lying recall | Standing recall | Median latency | p95 latency | Observed device memory |
|---|---:|---:|---:|---:|---:|
| YOLO11s zero-shot | 0.9697 | 0.9783 | 20.39 ms | 37.87 ms | 0.188 GiB driver |
| DINOv3 zero-shot | 0.8139 | 0.7724 | 267.87 ms | 298.86 ms | 1.433 GiB MPS driver |
| DINOv3 adapted | 0.9913 | 0.9756 | 264.10 ms | 287.08 ms | 1.433 GiB MPS driver |

The adapted DINO head missed 11/600 people at the locked operating point.
Visibility 20/40 was not the dominant residual difficulty in this selected
validation sample; the much smaller visibility70/100 groups had lower recall,
so subgroup conclusions require a larger independent evaluation.

## Training and provenance

Only the 923,622-parameter Full-MVR/FCOS readout was optimized; DINOv3 stayed
frozen. Initialization was the preserved RGB train5000 Full-MVR checkpoint
(SHA-256 `6c12d9b4d19eb42808ba2550065d5605f96901ad38b88abbf9e429b013e3b6d9`).
The run used seed 20261110, 2 epochs, 400 images/epoch, AdamW LR 3e-4,
weight decay 1e-4, SmoothL1(log1p LTRB), all-cell assignment, and geometric
centerness. Loss fell 0.7768→0.7336; both epochs were finite. Training took
29.22 seconds after feature extraction (113.05 seconds); peak MPS driver
memory was 1.145 GiB. The resulting checkpoint SHA-256 is
`2d96582c6cdb8876b3985d1e75b3e4a0d2de24c4b6b48a4c9d9a8ce8f0267d34`.

W&B runs:

- YOLO zero-shot: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2dht7aqo>
- DINO zero-shot: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/8vsq2str>
- DINO adaptation: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/p0fpllcy>
- Adapted DINO evaluation: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/3urzywz6>

## Locked independent test evaluation

On 2026-11-10, before test inference, the adapted checkpoint was re-hashed as
`2d96582c6cdb8876b3985d1e75b3e4a0d2de24c4b6b48a4c9d9a8ce8f0267d34`
and the calibration100 confidence threshold was frozen at 0.60. The official
thermal test partition contains 1,376 images and 1,577 person boxes from the
previously untouched sequences 055, 076 and 084. It has zero overlap with the
development data by sequence ID, repository path, image ID and exact image
SHA-256. All images are readable 640×480 intensity images; no test annotations
were excluded or out of bounds.

The model was evaluated once with no retraining, threshold selection or test
tuning. Online W&B run:
<https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/8qszdcz9>.
The run synced configuration and metrics only: zero media and zero artifacts.

| Split | Images / GT | AP | AP50 | AP75 | AR@100 | Recall | FP/img |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development val600 | 600 / 600 | 0.4783 | 0.9406 | 0.3799 | 0.5813 | 0.9817 | 0.3950 |
| Locked official test | 1,376 / 1,577 | **0.2460** | **0.6203** | **0.1404** | **0.3677** | **0.7280** | **0.7558** |

The fixed operating point produced 1,148 TP, 1,040 FP and 429 FN. Overall
recall 95% Wilson CI is [0.7055, 0.7494]. The test result fails the predefined
0.425 FP/image budget and does not reproduce the development gain.

### Visibility and pose subgroups

| Subgroup | GT | TP | Recall | Wilson 95% CI |
|---|---:|---:|---:|---:|
| Visibility 20 | 298 | 235 | 0.7886 | [0.7387, 0.8311] |
| Visibility 40 | 591 | 527 | 0.8917 | [0.8641, 0.9143] |
| Visibility 70 | 237 | 137 | 0.5781 | [0.5144, 0.6392] |
| Visibility 100 | 451 | 249 | 0.5521 | [0.5060, 0.5974] |
| Lying | 321 | 250 | 0.7788 | [0.7303, 0.8208] |
| Standing | 1,256 | 898 | 0.7150 | [0.6894, 0.7392] |

### Untouched-sequence decomposition

| Sequence | Images / GT | AP | AP75 | Recall | FP/img |
|---|---:|---:|---:|---:|---:|
| 055 | 168 / 360 | 0.3758 | 0.2398 | 0.8694 | 0.3095 |
| 076 | 511 / 511 | 0.0873 | 0.0219 | 0.4795 | 1.3053 |
| 084 | 697 / 706 | 0.3369 | 0.2188 | 0.8357 | 0.4605 |

Sequence 076 accounts for the dominant cross-sequence failure, but the test
set was not used to select a sequence, threshold or follow-up configuration.
The result demonstrates substantial sequence/domain sensitivity. The
authoritative read-only decomposition is `per_sequence_analysis_v2.json`;
the earlier `per_sequence_analysis.json` is superseded because its per-sequence
pose fields were incorrectly aggregate (AP and operating metrics were
unaffected).

## Final decision

**NO-GO for the current train400 thermal adaptation as a general model.** The
locked independent test failed both generalization and FP-budget criteria.
The val600 gain remains a valid within-protocol result, but it was not robust
across unseen sequences. Do not tune threshold 0.60 or retrain against this
now-observed test set. Any future thermal study must predeclare broader
training/calibration sequence coverage and reserve new independent sequences
or data for final confirmation.
