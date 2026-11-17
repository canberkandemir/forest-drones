# Phase 9 RGB–thermal feasibility and multimodal person detection

Date: 2026-11-17
Status: **COMPLETED FEASIBILITY CONSOLIDATION — NO NEW MODEL EXECUTION**

## Scope and decision boundary

This phase separates (1) genuine paired fusion, (2) unpaired cross-modal
adaptation, and (3) independent modality-specific detectors. Existing AOS and
RGBTDronePerson results were reused; no model was trained and no inference was
rerun. Consequently, no new W&B run was created. Any future execution remains
subject to mandatory online W&B initialization.

## Accessible dataset audit

| Dataset | Local modalities and scale | Boxes / masks | View and resolution | Visibility / sequence evidence | Pairing classification |
|---|---|---|---|---|---|
| ForestPersons | RGB; official JSON declares 67,686 train, 18,243 val and 10,553 test images; protected project subsets remain train5000/calibration200/val600/holdout1200 | Person boxes; no pixel masks | UAV FPV; 1920×1080 or 2288×1080 | 20/40/70/100 visibility and pose metadata; project manifests are image-disjoint where documented, not universally scene-disjoint | **Unpaired** with ForestPersonsIR: no shared frame IDs, timestamps or calibration |
| ForestPersonsIR | 9,347 present thermal and 6,908 present RGB-camera JPEGs from an incomplete accessible release | Person boxes; no masks; pose and visibility are encoded by category | UAV; 640×480 or 640×512 | Thermal train/val/test 6,583/1,388/1,376, sequence directories disjoint; physical-scene independence unverified | **Unpaired**: no pair ID, timestamp, calibration, transform or filename mapping |
| AOS raw | 6,271 RGB/thermal pose-slot pairs across 18 flights | No directly usable raw-view person boxes or masks | UAV RGB/thermal; released rectification and poses | Flight identity supports scene grouping | **Verified paired, not evaluation-registered**: pose pairing is valid, but raw-to-integral geometry and raw boxes are unavailable |
| AOS integral | 9,612 RGB plus 9,612 thermal 512×512 renderings | Shared official person boxes; no masks | Official virtual integral frame | 7 train, 1 validation and 10 test scene products | **Verified paired and registered in the official virtual frame**, but the 9,612 pairs are correlated variants of only 18 independent scene products |
| RGBTDronePerson | 6,125 same-filename 640×512 pairs; 4,900 train and 1,225 validation | 70,880 person/rider/crowd boxes; no masks; full labels use thermal reference and only 1,013 train pairs have modality-specific labels | Dual-camera UAV, very small people | No flight/video/scene/timestamp IDs; 53 strong cross-split near-neighbor validation pairs | **Verified paired but unregistered**: median center shift 12.04 px, median same-coordinate IoU 0.0332 |
| SARD mountain | 200 local RGB frames, 3840×2160 | 305 person boxes; no masks | Above-canopy RGB UAV | Strong frame-sequence correlation; no thermal stream | **Unpaired / RGB-only** |

The only locally accessible common-coordinate RGB–thermal benchmark is the
AOS integral representation. It must not be generalized to raw-view fusion or
treated as 9,612 independent observations. ForestPersons plus ForestPersonsIR
can support shared architecture or modality-specific adapters, but not
image-level fusion.

## Public paired-data discovery

| Candidate | Verified public facts | Access and relevance | Remaining gate |
|---|---|---|---|
| NII-CU MAPD | 5,880 aligned RGB+FIR drone pairs; RGB 3840×2160, thermal 640×512 before alignment; distortion correction and homography warp; boxes in RGB coordinates; `type`, `occluded`, and `bad` fields | Official labeled archive is 9.1 GB. The 4-channel subset keeps better-aligned `type=0`, `bad=0` examples. This is the strongest new paired candidate. [Official dataset page](https://www.nii-cu-multispectral.org/) | Not local. CC BY-NC-SA 3.0 and commercial-use contact requirement need intended-use approval. Official train/val sequence independence and residual registration must be audited after acquisition. |
| WiSARD | 26,862 visual-only, 29,989 thermal-only and 15,453 temporally synchronized pairs from wilderness UAV flights | Full archive 40.54 GB; one-flight sample 971.6 MB. Strong vegetation relevance. [Official WiSARD page](https://sites.google.com/uw.edu/wisard) | Official page verifies temporal synchronization, not spatial registration. One-flight sample cannot support leakage-safe train/validation/test evidence. The displayed license is software-oriented and does not unambiguously govern imagery. |
| VTUAV-det | Published detection derivative contains 11,392 train and 5,378 test RGB–thermal pairs and person/vehicle/cyclist labels | Potentially useful aerial benchmark; official RGBTDronePerson code reports results on it. [Official RGBTDronePerson implementation](https://github.com/NNNNerd/mmdet-rgbtdroneperson) | Not local; derivative annotation access, license, pairing geometry and sequence independence were not verified from an official downloadable release in this phase. |
| HIT-UAV | 2,898 thermal UAV images with person/vehicle boxes and flight metadata | Useful independent thermal transfer dataset, not fusion. [Official paper](https://arxiv.org/abs/2204.03245) | Thermal-only; cannot answer paired RGB–thermal fusion. |

No archive was downloaded. NII-CU is preferred over a large WiSARD download
because registration and common annotation coordinates are documented before
acquisition and its 9.1 GB payload is bounded.

## Baseline consolidation

The strongest historical RGB and thermal checkpoints are protocol-specific:

| Modality / dataset | Model | Checkpoint SHA-256 | Development result |
|---|---|---|---|
| RGB ForestPersons holdout1200 | YOLO11s train5000 | `cf30fae2b6fc08c84a26c9310114fb15fe60e844b6e510d09003372f785cf896` | AP 0.5710, AP75 0.6247, recall 0.9062, FP/image 0.3367 |
| RGB ForestPersons holdout1200 | Frozen Full-MVR FCOS | `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796` | AP 0.3628, AP75 0.2741, recall 0.8371, FP/image 0.3750 |
| RGB ForestPersons holdout1200 | LoRA Full-MVR FCOS | `67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400` | AP 0.3660, AP75 0.2657, recall 0.8392, FP/image 0.3933 |
| Thermal ForestPersonsIR val600 | train1000 Frozen Full-MVR FCOS, hard NMS, threshold 0.61 | `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650` | AP 0.5435, AP75 0.5622, recall 0.9933, FP/image 0.2250 |
| Thermal ForestPersonsIR val600 | train3000 q/v-LoRA Full-MVR FCOS, hard NMS, threshold 0.58 | `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383` | AP 0.5780, AP75 0.6095, recall 0.9983, FP/image 0.3650 |

These values are not an RGB-versus-thermal comparison: the images, people,
splits and acquisition conditions differ. Phase 8B learned quality prediction
remains a separate exploratory result and is not enabled here.

## Existing paired experiments

### AOS integral common-frame benchmark

The canonical test has 10 images and 57 GT people. All arms use the same
official virtual frame and validation-selected thresholds.

| Arm | AP | AP50 | AP75 | AR@100 | Recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|
| RGB | 0.0214 | 0.0752 | 0.0066 | 0.0632 | 0.0000 | 0.00 |
| Thermal | **0.2628** | **0.7390** | 0.0639 | **0.3632** | **0.4561** | 0.20 |
| Mean feature fusion | 0.1218 | 0.3603 | 0.0529 | 0.2491 | 0.0877 | 0.20 |
| Thermal-weighted fusion, α=0.90 | 0.2492 | 0.7269 | **0.0772** | 0.3491 | 0.3684 | 0.10 |

Mean fusion lost 21 thermal true positives and recovered none. Thermal-weighted
fusion reduced the damage but remained below thermal-only AP and recall. The
test is too small for a broad multimodal conclusion and provides no R20/R40
labels, but it is valid negative evidence within the AOS integral frame.

### RGBTDronePerson exploratory pilot and registration gate

On near-duplicate-filtered val1172, thermal/local-window fusion AP was
0.00053/0.00110 and recall 0.00301/0.00558 at 0.369/0.407 FP/image. The
RGB-to-thermal diagnostic exceeded the budget at 0.505 FP/image. Those numbers
do not establish valid fusion: a later image-only registration study found no
method reaching 80% success; affine and homography succeeded on 0/12 held-out
pairs, and the best available translation diagnostic retained 9.85 px median
and 23.54 px p95 center residual. No new RGBT model was run in Phase 9.

## Feasible architectures under current evidence

1. **AOS integral:** late, weighted-feature or modality-aware methods are
   technically executable in the shared virtual frame, but existing mean and
   thermal-weighted studies already failed to exceed thermal-only and the
   effective sample size is 18 scenes. Repetition is not justified.
2. **RGBTDronePerson:** independent RGB and thermal detectors are valid only in
   their own annotation frames. Box fusion and same-cell feature fusion remain
   invalid without a verified transform. Geometry-tolerant attention would
   still lack a valid common-coordinate evaluation target.
3. **ForestPersons / ForestPersonsIR:** modality-specific LoRA adapters or a
   shared architecture can be studied as **unpaired adaptation**. They cannot
   provide per-person complementarity, false-negative recovery or fused AP.
4. **NII-CU after authorization:** matched RGB-only, FIR-only and lightweight
   feature-fusion heads on the official 4-channel subset are the smallest new
   scientifically valid experiment. A sequence/group audit must precede any
   split creation.

## Occlusion, false positives, runtime and memory

- AOS has no ForestPersons-style visibility labels. Fusion reduced rather than
  improved person recovery; modality-specific false-positive attribution is
  underpowered with only 10 test images.
- RGBTDronePerson has tiny people but no verified visibility 20/40 labels.
  Local-window fusion recovered 40 and lost 10 thermal operating-point matches,
  but coordinate invalidity prevents interpreting this as deployable fusion.
- NII-CU supplies a binary `occluded` field and modality-visibility `type`, so
  it can support honest occlusion and complementary-modality analysis.
- Existing AOS timings are cached-feature/head timings (about 7.6–28.8 ms/image
  depending on arm/run), not end-to-end DINOv3 latency; peak memory was not
  recorded. RGBT cached-head timing is about 11.4 ms/image. These are not
  deployment measurements and are not compared to full RGB/thermal pipelines.

## Implementation and validation

Phase 9 adds a dependency-light pairing/split gate in
`src/forestpersons/rgb_thermal_feasibility.py`. It rejects incomplete pairs,
group leakage and any claim of registered fusion without a common coordinate
frame and explicit evidence. Existing registration and local-window fusion code
is unchanged. Machine-readable audit and result files are in
`configs/phase9_rgb_thermal_feasibility_20261117.json` and
`docs/benchmarks/phase9_rgb_thermal_existing_results_20261117.{json,csv}`.

Validation completed on 2026-11-17:

- focused pairing/fusion/registration/AOS suite: **19 passed**;
- maintained `tests/` regression suite: **446 passed, 3 skipped**;
- `compileall` for `src`, `scripts` and `tests`: passed;
- Phase 9 JSON/CSV and the complete experiment registry: parsed successfully;
- `git diff --check`: passed;
- the five referenced YOLO/Frozen/LoRA RGB and thermal checkpoint hashes were
  revalidated exactly.

An unrestricted repository-root `pytest` collection is not the maintained
suite and remains environment-dependent: the preserved official DEIMv2 tree
requires `tensorboard`, while root exploratory `test_dinov3.py` and
`test_yolo.py` require `ultralytics`. It stopped during collection with those
three missing optional dependencies; no Phase 9 test failed.

## Recommended next research step

Request approval for NII-CU's CC BY-NC-SA 3.0 use, then acquire only the
official 9.1 GB labeled archive. Before training, verify archive integrity,
train/validation sequence provenance, pair completeness, residual alignment
without GT-box fitting, and `type/occluded/bad` handling. If those gates pass,
run one matched DINOv3 ViT-S/16 Full-MVR FCOS comparison on identical pairs:
RGB-only, FIR-only and lightweight feature fusion, with thresholds selected on
training-derived calibration groups and evaluation on untouched groups.

This is a recommendation, not a prepared or executed experiment. Current local
data support technically valid AOS integral fusion only, and that bounded study
is already complete; they do not support another informative paired fusion run.
