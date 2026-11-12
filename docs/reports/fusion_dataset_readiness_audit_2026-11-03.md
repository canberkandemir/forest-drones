# Fusion Dataset Readiness Audit

Date: 2026-11-03

## Scope and workplan requirement

Davide's workplan places paired RGB--thermal data (WiSARD and
RGBTDronePerson) in the Fusion phase, alongside multi-view/temporal feature
aggregation and comparison with AOS integral images. This bounded audit used
only local files and prior verified reports; it performed no download,
training, inference, or dataset modification.

## Availability and integrity

| Dataset | Local data and annotations | Pairing/alignment evidence | Independent split status | Fusion readiness |
|---|---|---|---|---|
| WiSARD | **Absent.** No image, annotation, manifest, metadata, archive, or dataset-specific report was found under the project or local data root. | Not verifiable locally. Dimensions, timestamps, camera relation, annotation coordinates, and exhaustiveness are unknown. | Not verifiable locally. | **BLOCKED** pending official data, terms, and metadata. |
| RGBTDronePerson | **Absent.** No image, annotation, manifest, metadata, archive, or dataset-specific report was found under the project or local data root. | Not verifiable locally. Dimensions, timestamps, co-registration, annotation coordinates, and exhaustiveness are unknown. | Not verifiable locally. | **BLOCKED** pending official data, terms, and metadata. |
| AOS Stage 1 raw views | Present: 6,271 RGB/thermal pose pairs plus calibration, pose, KML, and COLMAP material. Raw frames have no directly usable person boxes. | Same-index pairing is verified from official pose arrays; rectification is available. Exact raw-to-integral projection is blocked by missing terrain/focal surface, virtual-camera configuration, and original 3D person contours. | Scene identities exist, but valid raw-view person evaluation is unavailable. | **BLOCKED for raw-view detection/fusion evaluation.** |
| AOS integral images | Present and verified: 9,612 RGB plus 9,612 thermal 512x512 PNGs, exact stem pairing, and byte-identical normalized YOLO labels. | Modalities share the official virtual image coordinates. This is verified representation-level correspondence, not raw-camera geometry. | Official scene-disjoint TRAIN/VALID/TEST folders are available. | **READY and already evaluated.** Thermal-only outperformed RGB and tested feature fusion; no repetition is justified. |
| Weitefeld pilot200 | Present: 200 images and 155 class-3 boxes. | No usable paired RGB--thermal or camera-calibration evidence in the local pilot. | Flight strips exist, but labels are not confirmed-person truth. | **NO-GO for person-fusion evaluation:** 0 confirmed people, 134 explicit non-person/no-abnormality records, 21 uncertain. |
| SARD mountain200 | Present: 200 RGB frames, 305 person boxes, 99 empty frames across seven correlated video segments. | RGB only; no thermal pairing or calibration. | No official split; any split must be by source-video segment. | **RGB transfer diagnostic only**, not an RGB--thermal Fusion dataset. Severe zero-shot domain shift remains documented. |

No local WiSARD/RGBTDronePerson files were hidden behind alternative directory
names identified by the project documentation: the only local paired
RGB--thermal dataset tree is AOS. The absence also means no scientifically
valid claims can be made yet about those datasets' image dimensions, timestamp
quality, registration, annotation frames, official partitions, or licensing.
The downloaded AOS data are declared CC BY 4.0; the accompanying JKU AOS code
has separate research/evaluation, non-commercial terms. SARD's local audit
found only an ambiguous `other-open` record and therefore retains a
research-only licensing caution.

## Resolvable issues versus external blockers

The AOS integral-image protocol is locally resolvable and already complete.
Its official labels support RGB-only, thermal-only, and same-frame fusion in
the shared 512x512 virtual coordinate frame. It does not validate raw-view
fusion. AOS raw-view work requires author-provided terrain/DEM or focal-surface
geometry, exact virtual-camera/integration parameters, and original 3D person
contours (or equivalent raw-frame annotations).

Weitefeld's semantic ambiguity cannot be repaired from the local records;
ground adjudication or confirmed-person identities are required. SARD lacks a
thermal modality and is unsuitable for the requested paired experiment.
WiSARD and RGBTDronePerson require external acquisition and license review
before even their basic pairing and split assumptions can be checked.

## Fusion-ready acquisition gate

The next new Fusion benchmark should use **WiSARD first**, because the workplan
identifies it as paired wilderness/SAR data and it is closer to the target
vegetation setting than the already-completed AOS integral feasibility study.
No model implementation should begin until an approved official release
provides all of the following:

1. RGB and thermal files plus a one-to-one pair manifest or authoritative
   sequence/timestamp mapping;
2. modality dimensions, camera calibration/registration or a documented claim
   of pixel co-registration, with a visual and numerical verification sample;
3. exhaustive person annotations and an explicit coordinate frame for each
   box (RGB, thermal, or shared registered frame);
4. scene/sequence identifiers and official train/validation/test lists, or
   enough metadata to construct leakage-safe scene-level partitions;
5. dataset license/terms permitting this company-internship research and the
   intended reporting of derived metrics.

After acquisition approval, the single prioritized preparation action is a
**read-only ingestion audit**: hash and count files, build a pair manifest,
verify 20 deterministic pairs and boxes visually, quantify registration error,
and freeze scene-disjoint splits before extracting features. The initial model
comparison should then be RGB-only versus thermal-only versus simple frozen
feature mean fusion under matched heads, training budget, and calibration-only
selection. Attention-based fusion is not justified before that baseline.

## Verdict

- **READY/COMPLETED:** AOS integral-image RGB--thermal benchmark.
- **BLOCKED:** AOS raw-view geometry; WiSARD and RGBTDronePerson local
  preparation.
- **NOT SUITABLE:** Weitefeld confirmed-person evaluation and SARD paired
  fusion.
- **NEXT ACTION:** obtain supervisor-approved official WiSARD access package
  and licensing terms, then execute the ingestion gate above. No Fusion model
  implementation should start before it passes.
