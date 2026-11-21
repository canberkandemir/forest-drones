# Phase 15 — Remaining datasets and cross-dataset generalization

**Execution dates:** 2026-11-20–21
**Scope:** bounded dataset audit, thermal zero-shot transfer to Song et al. POP,
and strict RT-DETR-L transfer to the existing SARD pilot. No detector was
trained or adapted in this phase.

## 1. Research objective and protocol

This phase asks whether the established ForestPersons RGB and thermal detectors
transfer to new aerial viewpoints, environments, scales and annotation
conventions. Ranking metrics use COCO bbox AP@[.50:.95], AP50, AP75 and AR@100.
Operating metrics use one-to-one matching at IoU 0.50. Source-domain operating
thresholds remain fixed for strict transfer. A target threshold is reported
only for POP, where validation scenes F13–F16 are disjoint from test scenes
T1–T3. The target FP budget is 0.425/image. No target test result influenced a
threshold or model choice.

Visibility metrics are reported only when released target annotations contain
visibility. POP, SARD and AOS do not; R20/R40 are therefore unavailable rather
than zero.

## 2. Historical dataset inventory

| Dataset | Local/access state | Annotation/evaluation state | Phase 15 role |
|---|---|---|---|
| ForestPersons RGB | Local | Canonical train/calibration/val/holdout protocols completed | RGB source context |
| ForestPersonsIR | Local bounded subsets | Thermal detection completed, including Frozen and LoRA checkpoints | Thermal source context |
| ForestBelongings | Local protected subset | Person/belonging metadata and FP studies completed | Not a person-detection transfer target |
| SARD v1.0 | Local pilot200 | 305 person boxes; YOLO/DINO historical evaluation completed | New RT-DETR strict transfer |
| AOS | Local | Canonical integral18 valid; raw-view reprojection blocked | Historical contextual result only |
| Weitefeld | Local pilot | Ambiguous labels prevent confirmed-person recall | Not evaluated again |
| RGBTDronePerson | Local | Thermal and fusion studies completed; alignment limitations documented | Not repeated |
| NOMAD | Metadata/paper available; images absent | Valid person boxes and visibility exist | Audit only |
| WiSARD | Images absent | Person boxes and synchronized streams described | Audit only |
| HERIDAL | Images absent | Person boxes described; release provenance unresolved | Audit only |
| Song et al. POP | Official validation/test acquired | Valid person boxes and scene split | New thermal transfer benchmark |

## 3. NOMAD audit

The exact dataset is **NOMAD**, an RGB aerial person dataset rather than one of
the unrelated robotics/navigation datasets with the same name. The official
release describes 42,825 frames at 5472×3078, 100 actors, five camera-distance
conditions (10/30/50/70/90 m), one person box per annotated frame and
visibility levels 10–100. Activities include walking, hiding, lying,
hiding-while-lying and swimming/drowning. Actor and sequence identifiers make
a leakage-aware split possible. The paper's ten-actor folds are not a canonical
held-out detection test, so a future benchmark must predeclare actors and
sequences before inference.

The official repository is [ArtRuss/NOMAD](https://github.com/ArtRuss/NOMAD)
and declares CC BY 4.0. Data are linked through Google Drive. The complete
archive size was not stated and the full 5472×3078 collection was not
downloaded under this bounded phase. NOMAD remains a strong future RGB
above-canopy transfer target once storage, exact archive hashes and a frozen
actor-disjoint test protocol are established.

## 4. WiSARD audit

The [official WiSARD page](https://sites.google.com/uw.edu/wisard) describes
26,862 visual frames, 29,989 thermal frames and 15,453 temporally synchronized
RGB–thermal pairs from wilderness UAV flights. The full archive is 40.54 GB;
the 971.6 MB sample contains one flight only and cannot support independent
train/calibration/test evidence. At execution time the machine had about 32
GiB free, so downloading/extracting the full archive was unsafe.

Temporal synchronization does not establish pixel registration, and the page's
license text is software-oriented rather than unambiguously tied to the human
imagery. Consequently WiSARD remains metadata-verified but not locally
validated. Phase 16 would require explicit imagery terms, the full package,
flight IDs, pair validation and a registration audit before any fusion claim.

## 5. HERIDAL audit

HERIDAL is a high-resolution RGB bird's-eye wilderness search-and-rescue
dataset with person boxes in VOC-style annotations. Historical descriptions
give 1,546 training and 101 test images with 3,229 person boxes. A modified
8.3 GB package is available from
[Zenodo record 5662351](https://doi.org/10.5281/zenodo.5662351), with published
MD5 `c2b625ae986898a870b9d8a907aefe45`; modified-package counts reported by
secondary material conflict with the original counts.

The original host was unavailable and the Zenodo record does not state a
license. No archive was downloaded. Until the package's relationship to the
original held-out split and its usage terms are verified, HERIDAL cannot be
treated as a reproduced benchmark.

## 6. Remaining workplan dataset: Song et al. POP

The **Partially Occluded Person (POP)** thermal dataset was selected because it
is small enough for bounded acquisition, has explicit person boxes and has a
released scene split. The official [OSF release](https://osf.io/kmcva/) archive
is 643,136,554 bytes. Its SHA-256
`14e7c4ddffe6555de1da9033217a7d95981fa1bc63f9cd6a514c348e593741cf`
and MD5 `bb083878d1853061bec25455028dddfa` matched the official metadata.

Only validation and test were extracted:

| Split | Scenes | Images | Person boxes | Validation result |
|---|---:|---:|---:|---|
| Validation/calibration | F13–F16 | 2,320 | 6,546 | All images readable; no missing, duplicate, invalid or out-of-bounds box |
| Locked test | T1–T3 | 900 | 1,840 | Same checks passed; no exact overlap with validation |

Every image is 1280×1024. The JPEG decoder reports RGB, but the data represent
thermal imagery; the evaluation converts to luminance and repeats the channel
without enhancement. The released COCO `area` field is incorrect for all
annotations (commonly 1.1), so the adapter explicitly recomputes `width ×
height`. No visibility labels are released. Filename prefixes provide scene
identity and filenames encode recorded altitude; they are not inferred from
image content.

## 7. Selected model/dataset pairs

- POP uses the existing ForestPersonsIR train1000 Frozen and train3000 q/v-LoRA
  ViT-S/16 Full-MVR FCOS checkpoints. This is modality-compatible zero-shot
  transfer. No RGB-trained detector is relabeled as thermal-adapted.
- SARD reuses the existing RGB pilot200 and historical YOLO11s/LoRA-MVR
  results. The Phase 14 RT-DETR-L train400 checkpoint is newly evaluated with
  its unchanged ForestPersons calibration200 threshold.
- AOS reuses only canonical integral18 historical results. These are not mixed
  with raw-view results or with ordinary camera frames.
- RT-DETR was not run on POP because its checkpoint is RGB-trained. POP's
  ForestPersonsIR checkpoints and SARD's RGB checkpoints isolate modality
  compatibility rather than introducing undocumented cross-modal conversion.

## 8. Cross-dataset benchmark results

### POP thermal test T1–T3

| Model/protocol | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen, source threshold 0.61 | 0.0122 | 0.0208 | 0.0117 | 0.0339 | 0.0538 | 0.0856 | 1.1756 |
| Frozen, POP-val threshold 0.63 | same ranking | same | same | same | 0.0495 | 0.0982 | 0.9289 |
| LoRA, source threshold 0.58 | 0.0128 | 0.0225 | 0.0130 | 0.0352 | 0.0543 | 0.0831 | 1.2256 |
| LoRA, POP-val threshold 0.61 | same ranking | same | same | same | 0.0457 | 0.0999 | 0.8411 |

Target calibration met the budget on F13–F16 (Frozen 0.3694, LoRA 0.3815
FP/image) but did not transfer to T1–T3. It reduced both recall and false
positives while still exceeding the test budget by 2.18× and 1.98×,
respectively. This is a calibration-transfer failure, not a threshold-selection
error on test.

At the strict source threshold, per-scene Frozen/LoRA recall was 0.1517/0.1617
on T1, 0/0.0015 on T2 and 0.0352/0.0276 on T3. T2 FP/image was 2.3566/2.2829.
The scene collapse dominates the pooled result.

### SARD RGB pilot200

| Model | Source budget | AP | AP75 | AR@100 | Recall | Precision | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | train5000 | 0.0052 | 0.0002 | 0.0482 | 0.0787 | 0.0138 | 8.5750 |
| LoRA Full-MVR FCOS | train5000 | **0.0160** | **0.0090** | 0.1000 | **0.1311** | **0.2000** | **0.8000** |
| RT-DETR-L | train400 | 0.0019 | 0.0005 | **0.1239** | 0.0525 | 0.0497 | 1.5300 |

RT-DETR has the highest AR@100, indicating more weakly ranked candidate
coverage, but the fixed source threshold yields only 16 TP, 306 FP and 289 FN.
It does not outperform the LoRA-MVR detector in AP, AP75, recall or operating
precision, and its FP rate is 3.6× the budget. The source training budgets also
differ (400 versus 5,000 images), so this is a same-target contextual comparison,
not a controlled architecture ranking.

### Historical AOS canonical integral18

YOLO11s AP/AP75/AR@100/recall/FP-image was
0.0128/0.0014/0.0616/0.0606/1.6111. LoRA-MVR was
0.0063/0.0002/0.0444/0.0303/1.5000. The sample has only 18 independent
canonical scenes and 99 people. These values describe the official integral
representation only; missing raw-view DEM, camera and 3D contour metadata still
blocks raw-view reprojection.

The complete machine-readable matrix is in
`docs/benchmarks/phase15_cross_dataset_generalization_20261121.json` and its
CSV companion. Source-domain context, controlled target rows, historical
context and incompatible representations are explicitly tagged.

## 9. Threshold transfer and domain shift

POP test median boxes are only 2.6–3.3% of image width and 3.5–4.3% of image
height by scene. ForestPersonsIR val medians are about 5.3–5.9% width and
7.7–11.5% height. Median normalized POP area is 0.10–0.13%, versus
0.52–0.67% in ForestPersonsIR: roughly four to six times smaller. This verified
scale shift, open-aerial background, distinct thermal rendering and different
box conventions jointly explain why source AP and operating calibration do not
transfer. They do not identify a single causal factor.

T2 is not simply the smallest-box scene: its median box is 42×37 px, while T1
and T3 are 34×36 and 33×44 px. Its near-zero recall and >2.28 FP/image therefore
implicate scene appearance/background and score calibration in addition to
scale. Altitude metadata has medians 50.0, 49.9 and 49.9 m for T1/T2/T3, so
altitude alone also does not explain the failure.

SARD contains 207 COCO-medium and 98 large source boxes. Historical YOLO and
DINO detected zero medium boxes; RT-DETR's high AR with low fixed-threshold
recall is consistent with weak ranking/calibration plus scale and background
shift. SARD annotation exhaustiveness has not been independently audited.

Across POP, SARD and AOS, the dominant measured result is missing detections
and target-specific false positives, with severe threshold transfer failure.
The evidence is not sufficient to attribute the gap exclusively to
localization or occlusion, because target visibility is unavailable and no
cross-dataset raw-candidate oracle was introduced in this phase.

## 10. W&B and reproducibility

Accepted online W&B evaluation runs in group
`phase15_cross_dataset_generalization`:

- POP Frozen: `4e89re7p`
- POP LoRA: `iks8tt2x`
- SARD RT-DETR-L: `vqt34zgo`

No images, datasets, predictions, checkpoints or model artifacts were
uploaded. Runs `i4jud7fc` and `ey5xjjvs` were rejected while correcting the
missing-visibility metric interface; `5tylmugg` stopped before inference
because the selected environment lacked Ultralytics. Their records are
preserved and are not result runs.

The generic evaluation fix now includes GT objects whose visibility is absent
in overall metrics while omitting only unsupported visibility subgroups. This
does not change ForestPersons behavior. POP adapters validate pairing,
coordinates, duplicate files, scene separation and source-area replacement;
RT-DETR evaluation verifies the checkpoint and manifest hashes before
inference.

Focused Phase 15 and detection-evaluation tests passed 17/17. The maintained
`tests/` regression suite passed 517 tests with 3 skips. Python compilation,
JSON/CSV parsing and `git diff --check` also passed. An unscoped repository-root
pytest invocation additionally discovers vendored DEIMv2 and two legacy smoke
files; collection requires optional TensorBoard/Ultralytics packages not
installed in the DINOv3 environment, so those files are not part of the
maintained suite.

## 11. Limitations and Phase 16 implications

1. No new target-domain training or optional adaptation was performed. POP is
   a true zero-shot/calibration-transfer result.
2. POP has no visibility labels, so it cannot answer R20/R40 transfer.
3. SARD pilot frames are sequence-correlated and annotation exhaustiveness was
   not independently audited.
4. AOS integral18 has only 18 independent scenes and is not raw-view geometry.
5. NOMAD, WiSARD and HERIDAL were not downloaded; their audits do not imply a
   reproduced benchmark.
6. The original internship workplan PDF was not found in the repository during
   this phase; dataset priority was cross-checked against existing project
   reports and the locally available NOMAD paper.

Phase 16 should not begin with model optimization based on these target test
sets. The highest-value dependency is a legally and geometrically verified,
grouped target dataset: NOMAD for RGB visibility-aware above-canopy transfer,
or full WiSARD for paired RGB–thermal work after flight and registration
validation. Any adaptation must reserve acquisition-disjoint calibration and
test groups before model development.

## 12. Conclusion

Phase 15 closes the bounded remaining-dataset audit and adds two reproducible
cross-domain evaluations. ForestPersonsIR Frozen and LoRA detectors both
collapse on POP, and validation-scene threshold calibration does not enforce
the FP budget on held-out scenes. RT-DETR-L exposes additional SARD candidate
coverage but does not improve deployable transfer under its fixed source
threshold. The consistent research finding is that scene, scale, modality
rendering and calibration shift dominate current cross-dataset deployment;
strong source-domain localization does not by itself guarantee transfer.
