# Multi-View Detection Feasibility Study

Date: 2026-11-06
Status: **CONDITIONAL GO — AOS only, pending author-provided geometry and annotation linkage**

## Scope and decision

This study reuses the completed ForestPersons multi-view experiments and the
existing AOS, SARD, Weitefeld, RGBTDronePerson, cross-dataset, and DINO-WM
audits. No model training, inference, download, pseudo-track construction, or
new registration experiment was performed.

Davide's workplan explicitly includes aggregation across views/time and
RGB–thermal fusion. The local evidence does not support another scientifically
valid ForestPersons pseudo-multi-view experiment. AOS is the only available
dataset with calibrated, genuinely overlapping aerial views, but its released
files still cannot connect raw-view DINOv3 detections to official person ground
truth. The project is therefore a **CONDITIONAL GO** for one future AOS pilot
after the missing metadata is obtained; it is currently blocked for execution.

## Dataset feasibility matrix

| Dataset | Genuine repeated observations | Identity / timing | Camera geometry | Person GT across views | Leakage / independence | Verdict |
|---|---|---|---|---|---|---|
| ForestPersons | Probable overlapping frames within filename-derived sequences; not verified as views of the same person | Frame order only; no timestamps or person track IDs | No poses, calibration, GPS, homographies, or depth | Per-image boxes and visibility/pose labels, but no cross-view identity | The audited 112/33 fusion split is sequence-disjoint, but its validation images were already used in the detector's original train5000 training | **BLOCKED** for genuine multi-view claims |
| AOS raw RGB/thermal | **Yes:** 18 calibrated flights and 6,271 synchronized RGB/thermal frame pairs | Per-frame pose files and fixed rig transform; no released person tracks | RGB/thermal intrinsics, rectification, COLMAP poses and KML are present | No raw-frame boxes or released 3D person contours; official boxes exist only in virtual integral-image coordinates | Official scene-disjoint train/validation/test scenes; correlated integral variants must not be counted as independent | **CONDITIONAL GO** after metadata recovery |
| AOS integral images | Synthetic-aperture products generated from multiple frames, not independent views | Scene identity is known; source-frame contribution/order is not fully released | Final 512x512 virtual representation is valid; exact raw-to-virtual construction is incomplete | Paired RGB/thermal YOLO labels are valid in integral coordinates | 9,612 renderings per modality represent only 18 independent scenes | **READY only for integral-representation evaluation**, not raw multi-view fusion |
| SARD | Seven correlated source-video segments in the 200-frame mountain set | Frame order is inferable; no timestamps or person track IDs | No calibration, camera poses, or verified inter-frame transforms | 305 per-frame boxes, but no cross-frame identity or visibility labels | No official split; frames are strongly sequence-correlated | **BLOCKED** |
| Weitefeld | Flight strips and nearby images exist | Strip indices only; no finding/person IDs or timestamps suitable for tracking | No released calibration or poses in the local pilot | 0 confirmed people; 134 explicit non-person findings and 21 uncertain annotations | Consecutive strip images are not independent and labels are non-exhaustive/ambiguous | **BLOCKED** |
| RGBTDronePerson | Synchronized RGB/thermal sensors, not multiple viewpoints of a scene/person | Matching filenames; no scene, flight, video, sequence, or timestamp IDs | No verified cross-modal transform; content registration was unstable | Modality-specific boxes have large coordinate disagreement (median same-coordinate IoU 0.0332) | Official image-disjoint split has likely sequence leakage | **NOT a valid multi-view dataset**; registration-dependent fusion remains NO-GO |

No local WiSARD, NOMAD, HERIDAL, or other annotated multi-view person dataset
was found. DINO-WM remains deferred because the local data has no verified
person tracks, temporal/action supervision, or leakage-safe world-model split.

## ForestPersons evidence

### Completed studies

1. The eight-group pilot improved recall from 0.875 to 1.000, but group
   qualification used annotation evidence and the sample was selection-biased.
2. The registration-only benchmark49 was the first defensible image-only
   selection study: 49 groups, 147 images, and 85 GT people. Equal feature
   averaging reduced recall from 0.8706 to 0.5882, rescued 2 people, and lost
   26. AP fell from 0.4142 to 0.2291 and AP75 from 0.3099 to 0.0628.
3. Only 23/85 reference GT boxes had IoU>=0.50 correspondence in both warped
   sources; 34/85 had none. A good background homography therefore did not
   establish same-person alignment.
4. Reference-preserving selective fusion restored recall to 0.8824 but added
   only one borderline visibility-100 detection, no visibility-20/40 gains,
   and lower AP75. It was developed after observing benchmark49 and was not an
   independent confirmation.
5. A 37,377-parameter learnable fusion module trained on 112 groups matched
   single-view recall on 33 sequence-disjoint groups (0.8542) with zero rescued
   and zero lost GT. It learned a near-reference-only gate. Because the base
   detector had already been trained on these train5000 images, this was not an
   independent detector evaluation.

These results show that filename sequence, ORB/RANSAC background registration,
and image similarity cannot establish person identity or person-region
alignment. Visibility-20/40 labels cannot be linked to a clearer observation
of the same person without track metadata.

### Current reproducibility after storage cleanup

- All 435 unique images referenced by the protected train5000 145-group audit
  remain readable.
- Only 62/147 benchmark49 view images remain; 85 are absent.
- All 24 pilot8 view images are absent.
- Historical manifests, diagnostics, predictions, metrics, and reports remain
  preserved. The two validation studies cannot be rerun from current local
  images without reacquisition, which is outside this task.

Representative preserved evidence:

- `outputs/multiview/forestpersons_val_benchmark49_seed20261016/evaluation/visual_examples/group_003_lost.jpg`
- `outputs/multiview/forestpersons_val_benchmark49_seed20261016/evaluation/visual_examples/group_007_rescued.jpg`
- `outputs/multiview/forestpersons_val_benchmark49_seed20261016/correspondence_analysis/target_alignment_vs_localization_change.png`

## AOS correspondence evidence and blocker

The local AOS release contains 18 scenes, 6,271 raw RGB frames, 6,271 thermal
frames, 36 pose JSON files, COLMAP reconstructions, 18 KML tracks, RGB/thermal
calibration and rectification, and 9,612 labeled integral images per modality.
The released 3x4 pose matrices were verified as COLMAP world-to-camera `[R|t]`,
and the RGB/thermal rig transform is internally consistent. A three-view F8
image-plane check obtained 124 and 156 RANSAC inliers with median reprojection
errors of 1.37 and 1.09 pixels. This validates background image overlap only;
it does not align elevated or moving people to official labels.

Exact raw-view-to-ground/virtual reprojection remains impossible because the
local release lacks:

1. Terrain/DEM/OBJ/PLY surfaces and their transforms into the COLMAP world
   frame.
2. Exact virtual-camera pose, intrinsics, focal surface, height/tilt convention,
   and integral normalization configuration.
3. Original 3D person contours or raw-frame person boxes with an explicit map
   to official integral-image annotations.
4. Exact source-frame ordering/selection and synchronization used by each
   released integral rendering.

KML trajectories alone cannot replace these items. The integral labels are
scientifically valid only in the released integral-image coordinate system.

## Evaluation validity and leakage

- Keep all ForestPersons train5000, calibration200, val600, holdout1200, and
  scene216 boundaries unchanged. Do not derive tracks across these splits.
- Do not treat the ForestPersons 112/33 fusion partition as an independent test
  of the detector; it only isolates fusion-module sequences.
- AOS has the strongest split provenance: seven training scenes, one validation
  scene, and ten test scenes. Only eight test scenes contain people. Statistical
  units must be scenes/people, not 9,612 augmented renderings.
- SARD's 200 mountain frames represent seven correlated clips and have no
  official split. Weitefeld strips and RGBTDronePerson near-duplicates also
  prevent claims of scene independence.
- Ground-truth boxes may diagnose held-out correspondence after a method is
  fixed, but may not estimate transformations, gates, tracks, or source-view
  selection at inference.

## Recommended bounded AOS experiment after metadata recovery

Do not implement this experiment until all four missing metadata items above
are supplied and a geometry-only consistency gate passes.

### Arms

1. **Single view:** one predeclared central raw RGB frame projected into the
   official virtual reference frame.
2. **Geometry-aware multi-view:** nine predeclared overlapping raw RGB frames,
   shared frozen DINOv3 ViT-S/16 features, exact terrain-aware projection, and
   reference-preserving weighted feature aggregation before the unchanged
   Full-MVR/FCOS detector.
3. **Official RGB integral image:** representation-specific reference only; it
   must not be described as a raw-view detector.

Start with frozen inference. Any later training must use official training
scenes only; select view count, gates, and score threshold on training/validation
scenes, then evaluate the official test scenes once. Report AP, AP50, AP75,
AR@100, recall, FP/image, IoU>=0.75 coverage, latency, memory, source-view
coverage, and scene/person-grouped uncertainty. R20/R40 are unavailable unless
the authors provide compatible visibility labels.

### Geometry gate and model GO criteria

- Projection convention and raw-to-integral annotation mapping must be exact
  and independently reproducible.
- Median held-out landmark reprojection error must be no more than one
  stride-16 cell, with an aspirational bound of 8 pixels; unstable scenes are
  rejected before detector evaluation.
- Multi-view must improve AP75 by at least 0.015 absolute or recall by at least
  0.02 over the matched single-view arm, keep FP/image at or below 0.425, and
  avoid a material AP or recall regression.
- Because AOS has only 18 independent scenes and ten test scenes, any positive
  result remains a bounded pilot requiring scene-grouped uncertainty, not a
  broad generalization claim.

## Final verdict

**CONDITIONAL GO.** AOS contains genuine calibrated multi-view flights and is
the sole credible local path to geometry-aware DINOv3 multi-view detection.
Execution is blocked until the authors provide terrain/virtual-camera metadata
and raw-view-to-person-label linkage. ForestPersons, SARD, Weitefeld, and
RGBTDronePerson do not currently support a new scientifically valid multi-view
person experiment. The next action is a targeted AOS metadata request followed
by the geometry-only validation gate above—not another detector or fusion run.
