# LogXY storage cleanup audit

Date: 2026-11-04
Status: **SAFE CLEANUP COMPLETED AND VERIFIED**

## Measurement summary

Fresh filesystem measurements were taken from:

- `/Users/canberk/Desktop/LogXY`
- `/Users/canberk/Documents/LogXY Project`

| Measurement | Size |
|---|---:|
| Desktop data/outputs tree, allocated (`du`) | 121.58 GiB |
| Repository, allocated (`du`) | 12.2 MiB |
| Desktop regular-file logical bytes | 121.23 GiB |
| Free disk before cleanup | 78.62 GiB |
| Verified SAFE payloads | **89.01 GiB** across 17,674 files |
| Expected Desktop tree after SAFE cleanup | **about 32.2–32.6 GiB** |
| Additional REVIEW candidates | 3.35 GiB logical |
| Measured Desktop tree after cleanup (`du`) | **34.02 GiB** |
| Measured filesystem free space after cleanup | **164.83 GiB** |

The approved target was achieved without deleting datasets, annotations,
checkpoints, reports, metrics, or unique predictions. Exactly 17,674 approved
manifest entries were deleted; no REVIEW or PROTECTED entry was touched.

Machine-readable artifacts:

- `outputs/storage_cleanup/storage_audit_20261104/safe_deletion_manifest.jsonl`
- `outputs/storage_cleanup/storage_audit_20261104/review_candidates.jsonl`
- `outputs/storage_cleanup/storage_audit_20261104/protected_paths.jsonl`
- `outputs/storage_cleanup/storage_audit_20261104/largest_30.tsv`
- `outputs/storage_cleanup/storage_audit_20261104/audit_summary.json`
- `outputs/storage_cleanup/storage_audit_20261104/execution_preflight_20261104.json`
- `outputs/storage_cleanup/storage_audit_20261104/deletion_result_20261104.json`
- `outputs/storage_cleanup/storage_audit_20261104/post_cleanup_integrity_20261104.json`

The SAFE manifest SHA-256 is
`68cff4445ca348af57e22d8c08119a40b1c94f08816eb827a03e96354bb8d931`.
It lists every deleted file by absolute path and byte size; it is not a glob or
directory-level approximation.

## Execution result

The manifest hash, count, byte total, path classes, regular-file status, and
individual file sizes all passed before deletion. Execution then removed
**17,674/17,674 files** totaling **95,579,025,889 logical bytes** (89.01 GiB).
There were no missing, changed, symlinked, skipped, or failed entries.

APFS free space increased by **94,082,662,400 bytes** (87.62 GiB), from
82,898,419,712 to 176,981,082,112 bytes. The difference from logical manifest
bytes is filesystem allocation/compression behavior. Allocated LogXY usage fell
from 121.59 GiB to 34.02 GiB.

Post-cleanup verification found zero manifest paths remaining, all seven REVIEW
paths present, all protected checkpoints and manifests present, all seven
protected JSON annotations/manifests parseable, all 7,216 ForestPersons images
present, all 13,394 extracted ImageNette images present, and all 17 cache-summary
JSON files preserved.

## Largest storage consumers

The complete ranked list of the 30 largest files/directories is saved in
`largest_30.tsv`. The principal consumers are:

| Path | Size | Classification |
|---|---:|---|
| `outputs/dinov3_mvr/` | 68.91 GiB | mixed; 63.14 GiB feature payloads SAFE |
| `outputs/dinov3_detector/` | 21.84 GiB | mixed; 21.77 GiB feature payloads SAFE |
| `data/aos/` | 14.30 GiB | PROTECTED |
| `data/images/` | 3.27 GiB | PROTECTED |
| `data/efficientad_aux/` | 2.91 GiB | mixed |
| `data/weitefeld/` | 2.62 GiB | PROTECTED historical dataset |
| `outputs/multiview/` | 2.19 GiB | mixed; 1.98 GiB feature payloads SAFE |
| `.venv-efficientad/` | 1.19 GiB logical | REVIEW |
| `outputs/aos/` | 0.73 GiB | mixed; 0.67 GiB feature payloads SAFE |

The largest single file is the verified ImageNette archive
`data/efficientad_aux/imagenette/imagenette2.tgz` at 1.450 GiB. The extracted
dataset is complete (9,469 train and 3,925 validation images), its source URL
and matching SHA-256 are preserved, and the completed EfficientAD checkpoint is
protected.

## SAFE deletion manifest

Only regenerable tensors, a redundant verified archive, and trivial generated
caches are classified SAFE:

| Candidate group | Files | Logical size | Why safe |
|---|---:|---:|---|
| `outputs/dinov3_mvr/features/**/*.npz` | 8,416 | 63.141 GiB | Frozen multi-layer features; retained images, manifests, cache scripts, local backbone weights, and model checkpoints permit regeneration. Eight JSON cache summaries are excluded and preserved. |
| `outputs/dinov3_detector/features/**/*.npz` | 8,816 | 21.770 GiB | Frozen final-layer features with the same retained regeneration prerequisites. Nine JSON cache summaries are preserved. |
| `outputs/multiview/forestpersons_learnable_fusion_train112_seed20261017/feature_cache/*.pt` | 145 | 1.982 GiB | Completed pilot; source images, group manifest, script, final checkpoint, metrics, and cache metadata are retained. |
| `outputs/aos/dinov3_rgb_thermal_detection_20261020/prepared/features/*.pt` | 266 | 0.672 GiB | Reconstructible from protected AOS data and retained code/checkpoints; completed metrics and models remain. |
| `data/efficientad_aux/imagenette/imagenette2.tgz` | 1 | 1.450 GiB | Official archive already checksum-verified and fully extracted; provenance is retained. |
| Project Python bytecode | 30 | 0.001 GiB | Generated bytecode only; virtual-environment files, the complete pytest cache, and mutable `.DS_Store` files are excluded. |

Deleting these payloads would not change any completed numerical result or
remove any trained checkpoint. The cost is that future cached-feature
training/evaluation would require feature extraction again. This is measured in
hours rather than minutes for the full train5000 caches and requires the
retained 7,216 ForestPersons images and local DINOv3 weights.

Fresh verification found 7,216 readable protected JPEGs plus one `.DS_Store`.
The train5000, val600, calibration200, independent holdout1200, and
scene-disjoint216 manifests remain present. Local
`facebook/dinov3-vits16-pretrain-lvd1689m` weights, both cache scripts, and the
best Full-MVR checkpoint are present. This establishes regeneration feasibility
without a new model-weight download.

## REVIEW candidates

These are not approved for deletion. Their exact paths/sizes are recorded in
`review_candidates.jsonl`.

| Path | Size | Reason for review |
|---|---:|---|
| `.venv-efficientad/` | 1.187 GiB | Reconstructible from pinned provenance, but keeping it enables direct EfficientAD reproduction. |
| `data/efficientad_aux/imagenette/imagenette2/` | 1.462 GiB | Externally regenerable, but exact EfficientAD retraining would require redownload if removed. |
| `outputs/deimv2_finetune/readiness_benchmark20_seed20261015/` | 0.328 GiB | Readiness checkpoints are not primary baselines, but removal prevents exact step replay. |
| `.venv-deimv2/` | 0.139 GiB | Deferred environment with useful compatibility history. |
| `data/sard/official_v1.0/.git/` | 0.115 GiB | Working data remain, but Git history preserves upstream provenance. |
| `outputs/colab_upload/` | 0.083 GiB | Appears to duplicate annotations/repository bundles; path dependencies were not fully disproved. |
| `runs/detect/` | 0.036 GiB | Likely superseded YOLO run products; may contain unique visuals/logs. |

Exact duplicate prediction files were detected, including tiled-inference and
postprocessing copies, but they remain REVIEW rather than SAFE because reports
refer to their historical paths. Their total saving is small relative to the
feature caches.

## PROTECTED artifacts

The audit explicitly protects:

- all 7,216 ForestPersons images, official annotations, and five required
  subset/evaluation manifests;
- all AOS, SARD, and Weitefeld data used by completed studies;
- best/reference YOLO11s, Frozen Full-MVR, LoRA Full-MVR, and EfficientAD
  checkpoints;
- all other unique trained checkpoints pending a separate checkpoint-retention
  decision;
- metrics, predictions, logs, visual diagnostics, reports, configurations,
  cache summaries, and experiment registry records;
- DINOv3 and YOLO environments needed by current work;
- source code and model weights;
- all Phase 4 preparation artifacts and sufficient headroom for the planned
  RGBTDronePerson acquisition.

`data/aos/` remains protected even though it is large: the raw and integral
representations are unique local inputs for completed geometry/fusion work.

## Executed deletion order and safeguards

1. Generated `.DS_Store`/bytecode/pytest cache (negligible, lowest risk).
2. Verified ImageNette archive (1.45 GiB; extracted copy retained).
3. Failed high-resolution 1008 feature payloads (about 20.4 GiB across MVR and
   final-layer caches).
4. Completed multiview and AOS feature payloads (2.65 GiB).
5. Val/calibration/holdout/scene-disjoint 672 feature payloads.
6. Train400/train5000 672 feature payloads last, because they are the most
   expensive to regenerate.

Deletion used exact manifest paths only; no broad recursive deletion targeted
`outputs/dinov3_mvr`, `outputs/dinov3_detector`, `outputs/aos`, or any dataset
root. The manifest and post-cleanup records preserve the full audit trail.

## Recommendation

The exact SAFE cleanup succeeded. LogXY now occupies 34.02 GiB allocated and
the filesystem reports 164.83 GiB free, leaving ample capacity for Phase 4
RGBTDronePerson. Keep all REVIEW candidates; deleting them is unnecessary.
