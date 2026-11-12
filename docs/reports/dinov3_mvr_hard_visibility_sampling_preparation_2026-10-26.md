# Frozen DINOv3 Full-MVR FCOS hard-example and visibility sampling

Date: 2026-10-27
Status: **COMPLETED — both sampling arms are NO-GO**

## Audit

The canonical cached-feature trainer is `scripts/train_dinov3_mvr_fcos.py`.
Its baseline uses frozen DINOv3 layers 3/6/9/12, the unchanged Full-MVR
readout and FCOS head, 20 epochs, AdamW at `3e-4`, weight decay `1e-4`, focal
alpha/gamma `0.75/2.0`, box-loss weight `2.0`, gradient clipping `5.0`, and
seed `20261012`. Every train5000 image is visited once per epoch in a seeded
permutation. The existing completed baseline checkpoint is reused rather than
retrained.

The train5000 manifest contains 1,250 target images per visibility stratum.
Existing validated summaries report 6,431 annotations and zero train/val
image overlap. Legacy reports differ slightly in per-annotation visibility
counts after the image-ID correction; therefore each prepared run records
actual exposure from the current loader instead of copying a stale total.

Previous validation analyses found heavy-occlusion confidence/localization
failures, but those val600 labels and outcomes are not used to construct hard
training weights. No suitable complete train5000 prediction dump was treated
as reusable evidence; a training-only cached-feature scoring pass is prepared.

## Controlled arms

1. **Baseline:** existing uniform-permutation Full-MVR checkpoint.
2. **Visibility sampling:** 5,000 draws with replacement per epoch. Image
   weights are 2.0/1.5/1.0/1.0 for visibility 20/40/70/100. A multi-person
   image receives the maximum person-level weight, not a sum. Missing
   visibility receives weight 1.0.
3. **Hard mining:** 5,000 draws with replacement per epoch from capped
   train-only scores. A positive is considered detected only at the predeclared
   training-only confidence 0.55. Score components are missed-positive fraction,
   best-candidate localization deficit, and predictions above confidence 0.30
   that remain unmatched at IoU 0.50. Weight is capped at 3.0.

The interventions are separate. They have identical optimizer-step budgets,
architecture, caches, losses, resolution, initialization seed, and epochs.
Weighted replacement necessarily changes unique-image exposure; this is logged
per epoch and is part of the intervention.

## Added implementation

- `src/forestpersons/training_sampling.py`: visibility parsing, deterministic
  weighted sampling, exact hard-score/manifest isolation, exposure accounting.
- `scripts/export_cached_mvr_predictions.py`: train-only prediction export from
  the completed baseline using existing caches.
- `scripts/build_mvr_hard_example_scores.py`: capped hard-example scores.
- `scripts/evaluate_mvr_sampling_experiment.py`: calibration200 threshold
  selection and unchanged holdout1200 evaluation, including paired gains/losses.
- Three JSON configurations under `configs/forestpersons/`.
- Focused sampler and hard-score tests.

Existing behavior is preserved when `--sampling-config` is omitted. Resume now
also rejects a changed sampling-configuration digest or hard-score-file digest.
Hard-score generation requires exporter metadata proving exact train-manifest
coverage, preventing accidental validation/test prediction input.

## Exact execution order

```bash
REPO="/Users/canberk/Documents/LogXY Project"
WORK="/Users/canberk/Desktop/LogXY"
export PYTHONPATH="$REPO/src:$REPO"
cd "$REPO"
```

### 1. Focused validation

```bash
"$WORK/.venv-dinov3/bin/python" -m pytest -q \
  tests/test_training_sampling.py \
  tests/test_hard_example_scores.py \
  tests/test_dinov3_mvr.py \
  tests/test_detection_evaluation.py
```

### 2. Produce train-only baseline predictions and hard scores

```bash
"$WORK/.venv-dinov3/bin/python" scripts/export_cached_mvr_predictions.py \
  --root "$WORK/data" --split train \
  --manifest "$WORK/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
  --checkpoint "$WORK/outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt" \
  --final-cache-root "$WORK/outputs/dinov3_detector/features/train_5000_seed20261012_short672" \
  --mvr-cache-root "$WORK/outputs/dinov3_mvr/features/train5000_layers3_6_9_short672" \
  --output-dir "$WORK/outputs/dinov3_mvr/hard_sampling/train5000_baseline_predictions" \
  --device mps

"$WORK/.venv-dinov3/bin/python" scripts/build_mvr_hard_example_scores.py \
  --root "$WORK/data" \
  --manifest "$WORK/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
  --predictions "$WORK/outputs/dinov3_mvr/hard_sampling/train5000_baseline_predictions/predictions_coco.json" \
  --prediction-metadata "$WORK/outputs/dinov3_mvr/hard_sampling/train5000_baseline_predictions/metadata.json" \
  --output "$WORK/outputs/dinov3_mvr/hard_sampling/train5000_baseline_hard_scores.json"
```

### 3. Train the two new arms sequentially

```bash
for ARM in visibility hard; do
  OUT="$WORK/outputs/dinov3_mvr/sampling/train5000_${ARM}_mvr_e20_seed20261012"
  caffeinate -i env PYTHONPATH="$REPO/src:$REPO" \
    "$WORK/.venv-dinov3/bin/python" scripts/train_dinov3_mvr_fcos.py \
    --arm mvr --root "$WORK/data" \
    --manifest "$WORK/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
    --final-cache-root "$WORK/outputs/dinov3_detector/features/train_5000_seed20261012_short672" \
    --mvr-cache-root "$WORK/outputs/dinov3_mvr/features/train5000_layers3_6_9_short672" \
    --sampling-config "$REPO/configs/forestpersons/mvr_sampling_${ARM}.json" \
    --artifact-root "$WORK" --output-dir "$OUT" --expected-samples 5000 \
    --epochs 20 --lr 3e-4 --weight-decay 1e-4 --box-loss-weight 2.0 \
    --focal-alpha 0.75 --focal-gamma 2.0 --gradient-clip 5.0 \
    --seed 20261012 --device mps 2>&1 | tee "${OUT}.log"
done
```

For resume, rerun one arm with the same arguments plus `--resume` and use
`tee -a`. Never reuse an output directory without `--resume`.

### 4. Prepare calibration/holdout caches only if absent

These commands skip existing files and do not download data or weights. Do not
use `--force`.

```bash
for SPLIT in calibration200 holdout1200; do
  if [ "$SPLIT" = calibration200 ]; then
    MANIFEST="$WORK/outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json"
  else
    MANIFEST="$WORK/outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json"
  fi
  FINAL="$WORK/outputs/dinov3_detector/features/${SPLIT}_short672"
  MVR="$WORK/outputs/dinov3_mvr/features/${SPLIT}_layers3_6_9_short672"
  "$WORK/.venv-dinov3/bin/python" scripts/cache_dinov3_features.py \
    --manifest "$MANIFEST" --image-root "$WORK/data/images" \
    --cache-root "$FINAL" --short-side 672 --device mps
  "$WORK/.venv-dinov3/bin/python" scripts/cache_dinov3_mvr_features.py \
    --manifest "$MANIFEST" --image-root "$WORK/data/images" \
    --final-cache-root "$FINAL" --mvr-cache-root "$MVR" \
    --layers 3,6,9 --short-side 672 --device mps
done
```

### 5. Calibration-locked comparison

```bash
"$WORK/.venv-dinov3/bin/python" scripts/evaluate_mvr_sampling_experiment.py \
  --root "$WORK/data" \
  --calibration-manifest "$WORK/outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json" \
  --holdout-manifest "$WORK/outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json" \
  --calibration-final-cache "$WORK/outputs/dinov3_detector/features/calibration200_short672" \
  --calibration-mvr-cache "$WORK/outputs/dinov3_mvr/features/calibration200_layers3_6_9_short672" \
  --holdout-final-cache "$WORK/outputs/dinov3_detector/features/holdout1200_short672" \
  --holdout-mvr-cache "$WORK/outputs/dinov3_mvr/features/holdout1200_layers3_6_9_short672" \
  --model "baseline=$WORK/outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt" \
  --model "visibility=$WORK/outputs/dinov3_mvr/sampling/train5000_visibility_mvr_e20_seed20261012/dinov3_head.pt" \
  --model "hard=$WORK/outputs/dinov3_mvr/sampling/train5000_hard_mvr_e20_seed20261012/dinov3_head.pt" \
  --output-dir "$WORK/outputs/dinov3_mvr/sampling/evaluation_calibration200_holdout1200_20261026" \
  --device mps
```

Expected evaluation outputs are `summary.json`,
`holdout_locked_metrics.csv`, and calibration/holdout COCO predictions for
all three arms. The summary contains training runtime, cached-head inference
latency, AP/AP50/AP75/AR@100, locked recall/precision/R20/R40/R70/R100,
actual FP/image at all budgets, and baseline-relative recovered/lost GT at the
0.425 calibration-selected operating point. It also records a calibration-only
preferred configuration: maximize R20, then R40, overall recall, and AP among
the calibration200 points satisfying FP/image <=0.425. Holdout metrics never
enter this selection rule.

## Resources and limitations

- Baseline train prediction export is cached-head-only and should be short.
- Prior matched Full-MVR runs required about two hours for 20 epochs on MPS;
  budget approximately 2–3 hours per new arm, run sequentially.
- Calibration/holdout feature extraction is needed only where caches are
  absent; it is the largest optional storage cost. Check free space first.
- holdout1200 has already informed prior research and is not an untouched final
  test. Any positive conclusion needs a newly frozen, preferably
  sequence/scene-disjoint subset from unused official validation images.
- One seed cannot separate sampling effects from training variance. Scale only
  after both methods are assessed under the locked protocol.

## Success decision

Recommend continuation only if a new arm increases R20/R40 and overall recall
at actual FP/image <=0.425 without material AP/AR loss. Improvements at a
holdout-tuned threshold do not count. Report unique-image exposure and all
visibility exposure totals alongside metrics so apparent gains cannot be
misattributed to an unchanged sampler.

## Verified execution

The focused suite passed **25/25 tests**. A complete train5000 prediction
export (5,000 images; 463,288 predictions) produced training-only hard scores
for all images. Both arms completed 20 epochs and 100,000 optimizer steps with
finite losses. Visibility training took 8,368.0 seconds and hard-sampling
training took 8,441.4 seconds. Peak reported MPS driver memory was 1.09 GiB.

The sampler changed exposure as intended. Across 20 epochs, visibility
sampling produced 36,440/27,412/18,146/18,020 image exposures containing
visibility 20/40/70/100 people, versus 26,377/24,798/24,630/24,225 for hard
sampling. Mean unique images per epoch were 3,068.1 and 3,125.45,
respectively; replacement reduced diversity relative to uniform sampling.

Calibration200 selected thresholds without holdout labels. The predeclared
rule preferred visibility sampling because calibration R20 was 0.7377 at
0.395 FP/image. Locked thresholds were 0.59/0.58/0.56 for
baseline/visibility/hard.

## Locked holdout1200 results

| Arm | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | R70 | R100 | Precision | FP/image | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform baseline | 0.3727 | 0.8178 | 0.2901 | 0.4897 | 0.8446 | 0.6334 | 0.7970 | 0.9184 | 0.9843 | 0.6933 | 0.4550 | 1234/546/227 |
| Visibility-aware | 0.3474 | 0.8071 | 0.2410 | 0.4700 | 0.8207 | 0.6334 | 0.7697 | 0.8980 | 0.9418 | 0.7433 | 0.3450 | 1199/414/262 |
| Hard-example | 0.3612 | 0.8073 | 0.2602 | 0.4831 | 0.8303 | 0.5894 | 0.7879 | 0.9242 | 0.9732 | 0.7220 | 0.3892 | 1213/467/248 |

The baseline threshold selected for the nominal 0.425 calibration budget
transferred to 0.455 FP/image and violated the holdout limit. Both new arms
remained below 0.425, but neither improved recall or R20. Visibility sampling
recovered 61 GT and lost 96 baseline detections (33 recovered and 33 lost at
visibility 20). Hard sampling recovered 59 and lost 80 (27 recovered and 42
lost at visibility 20).

At the secondary calibration-locked 0.35 point, actual holdout
recall/R20/FP-image was 0.8303/0.6070/0.3642 for baseline,
0.8063/0.6217/0.2908 for visibility, and 0.8145/0.5543/0.3308 for hard.
Visibility offers a small R20-versus-FP tradeoff there, but loses overall
recall, R40, AP, AP75, and AR and does not overturn the primary result.

## Final decision

- **Visibility-aware sampling: NO-GO** as a uniform-training replacement.
  Increased low-visibility exposure did not improve locked holdout R20 and
  materially reduced AP75, AR@100, and overall recall.
- **Hard-example mining: NO-GO.** It reduced R20 and overall recall while also
  reducing AP, AP75, and AR.

This is one seed, weighted replacement confounds emphasis with fewer unique
examples, and holdout1200 has been inspected previously. These negative locked
results do not justify scaling either sampler. Canonical artifacts are under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/sampling/evaluation_calibration200_holdout1200_20261026/`.
