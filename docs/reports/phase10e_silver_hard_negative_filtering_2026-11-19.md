# Phase 10E automatic silver-label hard-negative learning

Date: 2026-11-19

Status: **COMPLETED EXPLORATORY / NO MATERIAL DETECTOR BENEFIT**

## Protocol and leakage controls

Phase 10E removed the manual-review dependency for exploratory fitting while
keeping all Phase 10C labels and the protected 1,179-image ForestBelongings
partition outside training, calibration, feature selection and model
selection. The detectors, Full-MVR readout and FCOS head remained frozen.

Positive candidates are one-to-one ForestPersons person-GT matches at IoU
>=0.50. Silver negatives are the highest-scoring candidate per annotated
belonging with IoU >=0.30, after excluding candidates with IoU >=0.10 to any
released person or crowd/ignore box. They are noisy proxies, not verified false
positives. Images without person boxes were never assumed person-free.

The ForestBelongings training/calibration/development-evaluation groups remain
disjoint (325/169/45 images). ForestPersons train5000, calibration200 and
scene216 folders are disjoint. A cross-dataset screen over 5,416
ForestPersons and 539 ForestBelongings images found zero exact SHA-256 matches,
zero dHash-distance <=2 pairs, and minimum dHash distance 8. dHash is only a
coarse near-duplicate screen, not proof of physical scene independence.

## Data and models

| Partition | Reliable person positives | Silver belonging negatives | Negative images |
|---|---:|---:|---:|
| Training | 6,369 | 358 | 242 |
| Calibration | 234 | 274 | 146 |

Training negatives include clothes 139, shoes 93, bag 54, hat 48 and gloves
24. Calibration negatives cover all six belonging classes. To avoid exploiting
incompatible score scales, confidence was excluded: preserved train5000
positive predictions use the historical Full-MVR checkpoint, whereas Phase
10D negatives use the later frozen continuation. Both filters therefore use
only normalized width, height, log-area and log-aspect ratio. This makes the
experiment a geometry-proxy test, not visual person-versus-belonging learning.

The logistic model has 5 parameters; the 4-8-1 MLP has 49. Training-only
standardization and class-balanced BCE were used. Calibration selected the
largest negative suppression satisfying >=0.99 positive recall.

| Model | Calibration threshold | Positive recall | Silver-negative suppression |
|---|---:|---:|---:|
| Logistic | 0.17555 | 0.99145 | 0.02555 |
| MLP | 0.21008 | 0.99145 | 0.04745 |

## ForestPersons RGB evaluation

Evaluation uses the two-folder scene216 set, disjoint from train5000 and
calibration200. The historical detector confidence threshold 0.59 was held
fixed. The scene216 split has been examined previously and is a robustness
development set, not a fresh final benchmark.

| Configuration | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FN | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.43604 | 0.89759 | 0.33543 | 0.53908 | 0.88225 | 0.74194 | 0.63158 | 69 | 0.48611 |
| Logistic | 0.43605 | 0.89761 | 0.33543 | 0.53908 | 0.88225 | 0.74194 | 0.63158 | 69 | 0.48611 |
| MLP | 0.43512 | 0.89594 | 0.33544 | 0.53771 | 0.88225 | 0.74194 | 0.63158 | 69 | 0.48611 |

Neither filter changed the operating TP, FP or FN counts. The pre-existing
scene216 baseline itself exceeds 0.425 FP/image; filtering did not repair it.
The logistic AP change is numerical noise; the MLP slightly reduces AP and
AR@100.

## Frozen protected ForestBelongings evaluation

The model architecture and retention threshold were frozen before the
protected manifest, predictions or Phase 10C reviews were read.

| Configuration | Belonging-overlap candidates | Proxy suppression | Person TP/GT | Person recall |
|---|---:|---:|---:|---:|
| Baseline | 1,114 | — | 10/29 | 0.34483 |
| Logistic | 1,058 | 56 (5.03%) | 10/29 | 0.34483 |
| MLP | 1,079 | 35 (3.14%) | 10/29 | 0.34483 |

Wilson 95% intervals for proxy suppression are 3.89–6.47% logistic and
2.27–4.34% MLP. These are suppression of annotation-overlap candidates, not
verified false positives. Released-person recall is unchanged, but its 10/29
estimate is imprecise (Wilson 95%: 19.94–52.65%) and annotation completeness is
not established.

On the enriched 60-case Phase 10C reviewed sample, logistic suppresses 3/60
(5.0%, Wilson 1.7–13.7%) and MLP 5/60 (8.3%, Wilson 3.6–18.1%). For the primary
Frozen detector subset specifically, the counts are only 1/17 and 2/17. The
other reviewed rows originate from LoRA or YOLO; geometry-only application is
reported diagnostically and is not a matched detector claim. This selected
sample cannot estimate population false-positive rates.

## Runtime and W&B

Vectorized CPU filtering of 87,705 protected candidates took a median 0.220 ms
logistic and 0.703 ms MLP (5 and 49 parameters). This excludes detector
inference and Python data preparation. Online W&B runs were `8ks9v1qa`
(logistic) and `zmsrxa53` (MLP); both synced zero media and zero artifacts. A
preliminary cached-export run `u3h0lryc` failed before inference because the
post-cleanup train5000 cache was incomplete. The exporter now preflights every
cache before initializing W&B/output, and the experiment reused existing
predictions as requested.

## Interpretation

The central question is answered negatively for this bounded formulation.
Geometry-only silver learning can remove a small fraction of belongings-like
boxes without observed operating recall loss, but it does not improve
ForestPersons AP, AP75, AR@100 or FP/image. Verified suppression on the primary
detector is only one or two of 17 selectively sampled cases. Label noise,
incomplete person annotations, checkpoint provenance differences and strong
cross-dataset domain cues prevent treating proxy suppression as a validated
person–belonging classifier.

Phase 10E stops here. The original detector remains the reference; neither
filter is adopted as default and Phase 11 is not started automatically.

## Reproduction

```bash
cd "/path/to/LogXY Project"
export LOGXY_ARTIFACT_ROOT="/path/to/local/LogXY"
source "$LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/activate"
PYTHONPATH=src:. python scripts/run_forestbelongings_phase10e_silver_filter.py \
  --config configs/phase10e_forestbelongings_silver_filter_20261119.json \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/forestbelongings/phase10e_silver_filter_20261119/experiment_v1"
```

The command refuses to overwrite an existing output directory. Online W&B
must initialize before either model trains; images, raw predictions, datasets
and checkpoints are not uploaded.

## Validation

All 27 focused Phase 10C–10E tests passed. The maintained repository suite
passed with 484 tests and 3 skips; Python compilation, JSON/CSV validation and
`git diff --check` also passed. Historical detector checkpoints and protected
manifests retain their recorded hashes.
