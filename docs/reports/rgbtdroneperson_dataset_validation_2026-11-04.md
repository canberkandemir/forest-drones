# RGBTDronePerson extraction, integrity, and Fusion-readiness validation

Date: 2026-11-04
Status: **DATASET VALIDATED WITH KNOWN DEFECTS; FUSION PILOT PREPARED, NOT RUN**

## Acquisition and extraction

The manually acquired official archive was found at
`/Users/canberk/Desktop/LogXY/data/rgbt_dronesperson/RGBTDronePerson.zip`.
It is **1,573,829,771 bytes**, exactly matching the size advertised by the
official Google Drive release. Its locally recorded SHA-256 is
`8a52fcfa7d87bbdf70a0c9d1001f8868bf7f6ba73e0ca8b64d80c3cbae470972`.
The ZIP contains 18,383 safe relative entries; `unzip -t` passed. It was
extracted without overwriting files into
`data/rgbt_dronesperson/extracted_20261104/`, and the original archive was
preserved. Free space remained approximately 164 GiB after extraction.

The dataset remains subject to **CC BY 4.0** attribution. Derived LogXY work
must cite Yan Zhang et al., “Drone-based RGBT Tiny Person Detection,” ISPRS
Journal of Photogrammetry and Remote Sensing 204 (2023), 61–76,
<https://doi.org/10.1016/j.isprsjprs.2023.08.016>.

## Pair and annotation integrity

| Split | RGB | Thermal | XML | COCO annotations |
|---|---:|---:|---:|---:|
| Official train | 4,900 | 4,900 | 4,900 | 56,314 |
| Official validation | 1,225 | 1,225 | 1,225 | 14,566 |
| Total | **6,125** | **6,125** | **6,125** | **70,880** |

Every expected same-filename RGB/thermal pair exists and decodes. All images
are 640x512 and stored as three-channel JPEGs, including the thermal images.
There are no duplicate image IDs, filenames, annotation IDs, or exact
same-modality image hashes within or across the official splits.

The full COCO files contain four categories: person (ID 0), rider (ID 1),
crowd (ID 2), and uncertain (ID 3). Counts are:

| Split | Person | Rider | Crowd | Uncertain |
|---|---:|---:|---:|---:|
| Train | 43,169 | 4,633 | 7,172 | 1,340 |
| Validation | 11,009 | 1,447 | 2,004 | 106 |

The XML-to-COCO conversion is reproduced exactly as
`[xmin - 1, ymin - 1, xmax - xmin, ymax - ymin]`; zero XML/JSON mismatches
were found. The COCO coordinates therefore use zero-based `xywh` derived from
thermal-reference VOC boxes.

Known defects, which an adapter must handle without editing the release:

- `00065.jpg`, `00067.jpg`, and `00076.jpg` decode as 640x512 but their XML
  and COCO annotation canvas is 630x500. The extra margins contain real pixels.
- Train annotation ID 562 (`00076.jpg`, person) has box
  `[629, 187, 0, 9]` and zero area. It must be excluded, matching the official
  loader's non-positive-box filtering.
- No ForestPersons-style visibility field exists. R20/R40/R70/R100 must not
  be reported for this dataset.

The modality-specific subset files cover the same 1,013 train filenames:
11,666 thermal annotations and 11,532 visible annotations. They are the only
verified source for measuring cross-modal annotation displacement.

## Cross-modal alignment

Class-constrained Hungarian matching on the 1,013-image paired subset produced
11,182 human-region matches (person/rider/crowd), including 10,993 with center
distance at most 32 original pixels.

| Diagnostic | Result |
|---|---:|
| Median RGB/thermal center shift | 12.04 original px |
| 95th-percentile center shift | 23.31 original px |
| Median shift at short-side 672 | 15.80 px |
| 95th percentile at short-side 672 | 30.59 px |
| Median same-coordinate box IoU | 0.0332 |
| Human matches with IoU >= 0.50 | 1,055 / 11,182 (9.43%) |
| Human matches with IoU >= 0.75 | 599 / 11,182 (5.36%) |

The predeclared same-cell gate (median displacement <=8 and p95 <=16 resized
pixels) fails decisively. Pairing therefore does **not** justify direct
same-cell feature averaging. Thermal must be the reference coordinate frame
for the full release, and RGB information requires an alignment-tolerant
mechanism with a thermal-only fallback.

## Split integrity

The release contains an official 4,900/1,225 train/validation split and no
test split. No flight, video, scene, timestamp, or sequence metadata is
present. Scene-disjointness cannot be verified.

There is no exact train/validation image duplication. A paired visible+thermal
pHash diagnostic nevertheless found 57 validation pairs with combined Hamming
distance <=8 to a train pair; 53 also have thumbnail correlation >=0.95 in
both modalities. Visual inspection confirms several nearly identical views or
adjacent frames. This is strong evidence of sequence/scene leakage, although
pHash cannot assign authoritative scene IDs. The official split may be kept
for published-protocol comparability but must be described as
**image-disjoint with unresolved and likely scene leakage**.

## First controlled Fusion experiment

Use the official train/validation split while disclosing its leakage
limitation. Within official train, create a train-derived calibration partition
by grouping numeric neighbors and near-duplicate components; call this a
leakage-reduction proxy, not a verified scene split. Keep official validation
locked until the model, fusion rule, and thresholds are selected.

Use a one-class **human-region** task: merge person/rider/crowd and treat
uncertain regions as ignore. Report category-stratified recall separately. All
boxes are evaluated in the thermal-reference coordinate frame.

Matched arms:

1. **Thermal-only:** frozen ForestPersons DINOv3 ViT-S/16 encoder, thermal
   replicated to three channels, and a fresh shared FCOS head.
2. **RGB-only to thermal reference:** identical encoder/head protocol,
   supervised with thermal-reference labels. This is not native RGB-box
   evaluation.
3. **Alignment-tolerant RGB+thermal Fusion:** thermal-reference patch queries
   attend/select over a fixed 5x5 RGB patch neighborhood (roughly +/-2
   stride-16 cells), followed by reference-preserving fusion with a
   thermal-only fallback when correspondence is weak. The window is fixed
   from the training-only displacement audit; validation does not tune it.

Keep short-side 672, frozen encoder, head initialization digest, optimizer,
steps, losses, decoding, top-300, NMS, and seed matched. Calibration chooses
each arm's threshold under FP/image <=0.425. Report AP, AP50, AP75, AR@100,
precision, recall, FP/image, category/size breakdowns, recovered/lost
instances, latency, and peak memory. Do not compare these numbers directly
with ForestPersons.

**GO:** Fusion improves AP or AR@100 by at least 0.015 absolute, or recall by
at least 0.02, over thermal-only while satisfying FP/image <=0.425 and without
a material person-category regression. Otherwise the approach is NO-GO.

Because no verified scene-disjoint test exists and strong split leakage is
present, any positive result is dataset-specific evidence requiring later
confirmation on WiSARD or another grouped RGB-thermal dataset.

## Reproducibility artifacts

- Validator: `scripts/validate_rgbtdroneperson.py`
- Corrected run:
  `/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/validation_20261104_rerun1/`
- Pair manifest: `pairs_all.jsonl`
- Summaries: `integrity_summary.json`, `alignment_summary.json`,
  `split_integrity.json`
- Diagnostics: `alignment_matches.csv`, `near_duplicate_diagnostic.csv`
- Visuals: `alignment_gallery.jpg`, `near_duplicate_gallery.jpg`

No model training or inference was run.
