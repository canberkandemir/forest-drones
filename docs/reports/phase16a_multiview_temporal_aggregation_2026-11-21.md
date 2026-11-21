# Phase 16A — Multi-view detection and temporal aggregation

**Date:** 2026-11-21

## 1. Objective and bounded execution

Phase 16A investigated whether existing LogXY detections can benefit from
multiple views or adjacent frames without changing DINOv3 ViT-S/16, Full-MVR
or FCOS. DINO-WM, retraining and deployment optimization were excluded.

The audit found no locally evaluable geometry-based multi-view dataset. Two
frame-level temporal studies were therefore executed from preserved
predictions:

1. SARD pilot200: image-derived clips 1–3 for calibration and clips 4–7 for
   evaluation.
2. Song et al. POP: official validation scenes F13–F16 for calibration and
   scene-disjoint test scenes T1–T3 for evaluation.

The temporal method changes confidence only. It does not create, move or
propagate boxes; assign identities; or claim ground-truth tracks. Actual
evaluation used mandatory online W&B. No model inference was needed.

## 2. Historical multi-view work

ForestPersons has sequence-like filenames and per-image boxes but no verified
person identities, timestamps, camera poses or calibration. Its historical
three-image groups are therefore pseudo-multiview research, not physical-person
multi-view recall.

### Historical benchmark49

| Method | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single reference | 0.4142 | 0.3099 | 0.5094 | 0.8706 | 0.6667 | 0.8000 | 0.2449 |
| Equal aligned mean | 0.2291 | 0.0628 | 0.3600 | 0.5882 | 0.6667 | 0.6000 | 0.4286 |
| Reference-preserving selective | 0.4183 | 0.2758 | 0.5235 | 0.8824 | 0.6667 | 0.8000 | 0.2245 |

Equal averaging rescued two GT but lost 26. Selective fusion added one
visibility-100 match and no R20/R40 gain, while reducing AP75. It was designed
after benchmark49 inspection and lacks independent confirmation.

The later 37,377-parameter learned gate matched single-view recall exactly on
33 fusion-validation groups (0.8542) and recovered/lost zero GT. It learned an
almost reference-only behavior. The base detector had already trained on these
images, so the sequence split isolates the fusion gate rather than detector
generalization.

Historical RGB–thermal experiments are not multi-view evidence. AOS integral
images are rendered products, and RGBTDronePerson files are paired modalities
with substantial registration disagreement.

## 3. Dataset feasibility inventory

| Dataset | Case | Ordering/timing | Geometry | Person correspondence | Phase 16A use |
|---|---|---|---|---|---|
| AOS raw | A, geometry verified but evaluation blocked | Ordered pose slots; no timestamps | Intrinsics, rectification and COLMAP poses available | No raw boxes/3D contours or raw-to-integral label map | No new detector experiment |
| AOS integral | Not independent views | Scene IDs only | Valid 512×512 virtual coordinates | Integral labels only | Historical representation context |
| POP | B, verified ordered sequences | Consecutive frame indices; no timestamps | No calibration/poses | Per-frame boxes; no IDs/tracks | Scene-disjoint temporal evaluation |
| SARD pilot200 | B, bounded ordered sequence | Frames 1–200; seven dHash-derived clips; no timestamps | None | Per-frame boxes; no IDs/tracks | Bounded temporal evaluation |
| ForestPersonsIR local subsets | C, sparse sequence samples | Reliable sequence/frame names but intervening frames are missing | None | Per-frame boxes; no IDs/tracks | Inventory only |
| ForestPersons RGB | C, unverified grouping | Filename-derived order only | None | Per-image boxes; no IDs/tracks | Historical pseudo-multiview only |
| RGBTDronePerson | C, paired modalities | No verified sequence/timestamps | Registration failed | Modality-specific boxes disagree | Not temporal data |
| WiSARD | C, metadata-only locally | Synchronization reported, files absent | Not locally verified | IDs/tracks not verified | Requires acquisition audit |
| NOMAD | C, metadata-only locally | Sequences and actor IDs reported, files absent | No camera geometry | Potential actor-level grouping | Future acquisition candidate |

### AOS blocker

AOS remains the only local source with genuine overlapping calibrated flights:
18 scenes, 6,271 synchronized RGB/thermal frame pairs, camera calibration,
rectification and poses. Background reprojection is verified. Detection fusion
cannot be scored because the release still lacks terrain/DEM geometry, exact
virtual-camera construction, raw person boxes/3D contours and the source-frame
mapping used for integral annotations. Integral labels cannot be transferred
back to raw views by approximation.

### WiSARD and RGBTDronePerson

WiSARD's 15,453 synchronized pairs remain unavailable locally, and temporal
synchronization would not by itself establish registration or person tracks.
RGBTDronePerson has 6,125 paired RGB/thermal images but no verified video,
flight, timestamp or track identifiers. Its pairs were not treated as
consecutive frames.

### ForestPersonsIR

Official sequence directories establish grouping and filename order, but the
local calibration100/val600 subsets are sparse samples. Calibration sequence056
contains only 18 immediately consecutive transitions; the three validation
sequences contain 141 in total. Using adjacent entries as adjacent video frames
would silently bridge missing frames, so ForestPersonsIR was not selected.

## 4. Temporal method

For every existing detection in frame `t`, the method searches predeclared
neighbor frames in the same segment. Each neighbor contributes the highest
score of a box whose IoU with the current box exceeds the association threshold.
The new score is

`(1 - alpha) * current_score + alpha * mean_neighbor_support`.

An unmatched neighbor contributes zero. A segment boundary with no available
neighbor leaves the score unchanged. Coordinates, candidate count and detector
weights remain fixed.

SARD calibration compared 2/3/5-frame windows, IoU 0.10/0.30/0.50 and alpha
0.25/0.50/0.75. It selected the highest calibration AP, then AP75, then the
smaller window. Each model's operating threshold was selected independently on
calibration at at most 0.425 FP/frame. All selected methods used a causal
two-frame window and IoU 0.50. YOLO and LoRA selected alpha 0.75; RT-DETR
selected 0.25.

POP used the fixed two-frame/IoU0.50/alpha0.75 configuration selected before
POP evaluation. Only the score threshold was selected on F13–F16. T1–T3 were
not used for configuration or threshold selection. Missing frame numbers in
T2/T3 create new segment boundaries rather than being bridged.

## 5. SARD temporal results

Calibration comprises 90 frames in derived clips 1–3; evaluation comprises
110 frames and 275 GT in clips 4–7. Boundaries were inherited from the
pre-existing 16×16 dHash transition audit and did not use GT or predictions.
This is not an official split and contains only one positive calibration clip.

| Model | Method | AP | AP75 | AR@100 | Recall | FP/frame | Recovered/lost |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11s | Single frame | 0.00030 | 0.00003 | 0.02655 | 0.0000 | 0.1364 | — |
| YOLO11s | Temporal | 0.00025 | 0.00003 | 0.02655 | 0.0000 | 0.1182 | 0 / 0 |
| LoRA-MVR | Single frame | 0.00862 | 0.00636 | 0.06327 | 0.0982 | 2.1273 | — |
| LoRA-MVR | Temporal | 0.00405 | 0.00349 | 0.06255 | 0.0655 | 1.9818 | 0 / 9 |
| RT-DETR-L | Single frame | 0.00129 | 0.00009 | 0.08909 | 0.0182 | 0.9091 | — |
| RT-DETR-L | Temporal | 0.00046 | 0.00004 | 0.06436 | 0.0145 | 1.7273 | 0 / 1 |

All displayed operating thresholds were selected on clips 1–3. Only YOLO
stayed within the evaluation FP budget, but it detected no evaluation GT.
LoRA and RT-DETR exceeded the budget before and after temporal scoring. No
model recovered a new evaluation GT; temporal LoRA lost nine and RT-DETR lost
one.

The source-threshold references on the same 110 frames were also poor: YOLO,
LoRA and RT-DETR recall was 0.0182/0.0982/0.0436 at
7.90/1.45/2.00 FP/frame. Temporal processing cannot compensate for missing or
mislocalized candidates in the hardest SARD clips.

## 6. POP scene-disjoint temporal results

POP provides the stronger temporal protocol: 2,320 calibration images in
F13–F16 and 900 independent test images with 1,840 boxes in T1–T3. No identity
or visibility labels are available.

| Model | Method | AP | AP75 | AR@100 | Recall | FP/frame | Recovered/lost |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen thermal MVR | Single frame | 0.01217 | 0.01165 | 0.03391 | 0.0495 | 0.9289 | — |
| Frozen thermal MVR | Temporal | 0.01080 | 0.01064 | 0.03391 | 0.0397 | 4.2111 | 10 / 28 |
| LoRA thermal MVR | Single frame | 0.01278 | 0.01296 | 0.03522 | 0.0457 | 0.8411 | — |
| LoRA thermal MVR | Temporal | 0.01211 | 0.01187 | 0.03522 | 0.0451 | 3.5267 | 23 / 24 |

Temporal calibration met the budget on F13–F16 at 0.3685 FP/frame Frozen and
0.3155 LoRA. It failed severely on T1–T3. Detection-support fractions increased
from 0.420 to 0.596 Frozen and 0.365 to 0.601 LoRA, but many supported boxes
were persistent background false positives. Increased persistence is therefore
not evidence of a persistent person.

Frozen temporal scoring lost 28 baseline matches while recovering ten; LoRA
lost 24 and recovered 23. Ranking AP/AP75 declined for both. AR@100 is
unchanged because candidate boxes are unchanged. The method cannot recover a
person when no suitable current-frame proposal exists.

## 7. Occlusion, localization and false positives

The new SARD and POP targets lack visibility labels, so heavy-occlusion R20/R40
cannot be measured. Historical ForestPersons benchmark49 is the only supported
visibility evidence: equal fusion did not improve R20 and reduced R40;
selective fusion matched the single-view R20/R40 rather than improving them.

Temporal score aggregation does not alter localization. Unchanged POP and SARD
AR@100 where candidate order remains similar, together with zero net recovery,
shows that confidence persistence is not a substitute for new candidate
coverage. POP additionally demonstrates that false positives can be temporally
stable in repeated aerial backgrounds.

No NMS type, candidate budget, box geometry or detector threshold was tuned on
an evaluation sequence.

## 8. Computational cost

The selected SARD aggregation cost for all 200 frames was 0.0135 s YOLO,
0.2237 s LoRA-MVR and 3.3816 s RT-DETR, corresponding to approximately
0.07/1.12/16.91 ms per frame. RT-DETR is slower because 300 queries per frame
produce many pairwise comparisons. POP scoring over all 3,220 validation/test
frames took 0.7375 s Frozen and 0.5869 s LoRA (about 0.23/0.18 ms per frame).

Aggregation ran on CPU and allocated no MPS memory. Diagnostic process maximum
RSS, including Python and loaded predictions, was 291 MiB for SARD RT-DETR and
375 MiB for POP LoRA validation. These costs exclude detector inference; they
must be added to the existing model latency.

## 9. W&B and reproducibility

Accepted online W&B runs in group
`phase16a_multiview_temporal_aggregation`:

- SARD calibration/evaluation: `1841p491`
- POP scene-disjoint evaluation: `7kojztwn`

No images, videos, datasets, raw predictions, checkpoints or model artifacts
were uploaded. Local output summaries are under
`outputs/phase16a_multiview_temporal_aggregation_20261121/` and remain outside
Git.

The implementation records hashes for manifests, annotations, predictions and
the RT-DETR checkpoint. Tests cover frame ordering, gap boundaries, segment
isolation, two/three-frame behavior, unsupported detections, unchanged box
coordinates and configuration validation. The focused Phase 16A validation
passed 52 tests, and the maintained suite passed 525 tests with 3 skips.

## 10. Limitations and conclusion

- No available dataset supports a new evaluable geometry-based multi-view
  experiment. AOS has verified geometry but lacks raw-view label linkage.
- Neither temporal target has person identities or timestamps. Frame-level
  detection metrics are valid; ID switches, fragmentation and person-level
  multi-frame recall are unsupported.
- SARD's split is derived, small and not official. Its calibration set contains
  only one positive clip.
- POP is scene-disjoint but has no visibility labels and exhibits strong scene
  shift.
- Simple box-IoU persistence assumes limited motion and does not compensate for
  camera motion, person motion or missed proposals.

The executed evidence does not support adopting confidence/persistence
aggregation. It increased temporal consistency while reducing ranking quality
or recall and amplifying persistent false positives. The original single-frame
detectors and historical thresholds remain the reproducible references.

## 11. Phase 16B DINO-WM prerequisites

Before a DINO-WM study, the project needs:

1. Locally available, legally usable contiguous video with reliable timestamps
   or frame cadence.
2. Acquisition/scene-disjoint train, calibration and test sequences fixed
   before development.
3. Verified person tracks or an evaluation design that explicitly avoids
   identity and action claims.
4. Camera-motion metadata or validated motion estimation for correspondence.
5. A clear world-model training target and action/conditioning definition;
   ordinary filename order is insufficient action supervision.
6. Official implementation/weights and an MPS compatibility audit, including
   any CUDA-only attention or video-decoding dependencies.
7. Storage and runtime estimates for contiguous clips rather than sparse
   still-image subsets.

NOMAD may offer actor/sequence grouping after acquisition; WiSARD may offer
synchronized streams after access and geometry validation. Neither is locally
ready. DINO-WM should remain separate from this completed Phase 16A evidence.
