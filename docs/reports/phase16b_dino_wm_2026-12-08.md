# Phase 16B — DINO-WM and temporal feature prediction

**Date:** 2026-12-08
**Status:** completed bounded action-free feature-prediction study; person-detection evaluation unavailable

## 1. Original DINO-WM and LogXY adaptation

The original DINO-WM freezes a DINOv2 patch encoder and trains a modified ViT
transition model over spatial patch tokens, action tokens and optional
proprioception. Frame-level causal attention prevents access to future states.
Teacher-forced trajectory slices predict future DINO features with latent MSE;
autoregressive rollouts are used by latent-space model-predictive control to
optimize action sequences toward a goal image. An independent transposed-conv
pixel decoder is optional and is not required for planning. The official code
targets Linux/NVIDIA robotics environments and is MIT licensed.

This phase is **not** a faithful reproduction. LogXY uses frozen DINOv3
ViT-S/16, has no drone actions or proprioception, performs no planning and does
not decode pixels. It tests a DINO-WM-inspired action-free one-step feature
predictor on verified aerial sequences. The canonical DINOv3 + Full-MVR + FCOS
detector and every historical checkpoint remain unchanged.

Primary sources: [paper](https://proceedings.mlr.press/v267/zhou25t.html),
[official implementation](https://github.com/gaoyuezhou/dino_wm), and
[project page](https://dino-wm.github.io/).

## 2. Dataset eligibility

| Dataset | Verified temporal evidence | Missing information | Phase 16B use |
|---|---|---|---|
| ForestPersons | sequence-like filenames only | timestamps, cadence, actions, poses, tracks | excluded |
| ForestPersonsIR | released sequence folders; bounded local subsets are sparse | timestamps/cadence, actions, poses, tracks | excluded |
| POP | verified ordered F/T sequences and frame indices | timestamps, actions, poses, tracks; archive has only protected val/test | historical evidence only |
| SARD | seven correlated clips inferred by dHash transitions | timestamps, official trajectory split, actions, poses, tracks | historical evidence only |
| AOS raw thermal | genuine flights; timestamped filenames; per-frame camera poses; official scene split | drone actions, proprioception, raw-frame person boxes/tracks | selected for feature prediction |
| RGBTDronePerson | synchronized modality pairs | sequence/video/timestamp IDs and verified registration | excluded |

No dataset supports Branch A. Zero actions were not substituted. AOS supports
Branch B because thermal filenames encode acquisition time, the pose files map
each frame to a calibrated flight and the official seven-train/one-validation/
ten-test scene split prevents acquisition leakage. POP could support ordered
inference, but its available F13–F16 and T1–T3 partitions are already protected
development/test evidence and its archive contains no independent training
split.

## 3. Historical temporal evidence

- ForestPersons equal, selective and learned multi-view fusion produced no
  validated V20/V40 improvement.
- POP Frozen score persistence reduced recall .0495→.0397 and increased
  FP/image .9289→4.2111.
- SARD LoRA score persistence reduced recall .0982→.0655 while FP/image changed
  2.1273→1.9818.

Those methods only re-ranked existing boxes. They neither predicted features
nor created candidates and are not DINO-WM experiments.

## 4. Protocol and implementation

The official AOS split was preserved: train F8/F10/O1–O5, validation O6 and
test F0–F7/F9/F11. Three observed frames predict the fourth. Every adjacent
timestamp differs by one or two seconds; gaps are rejected. Windows do not
overlap and no scene or frame crosses partitions. The bounded sample contains
84 train, 24 validation and 37 test windows (580 unique frames).

Sixteen-bit `thermal_rect_meanAdj` images are mapped deterministically from the
1st/99th percentiles to 8-bit, channel-repeated and processed by the locally
cached web-pretrained DINOv3 ViT-S/16. Frozen normalized patch grids are
16×16×384. Features are retained in CPU memory only; no persistent feature
cache was generated.

The 173,856-parameter predictor projects features to 96 channels, adds learned
spatial/temporal positions, applies one four-head block-causal transformer
layer and predicts the next normalized feature grid. DINOv3 and target features
are detached. AdamW trains the predictor for 12 epochs with mean patch cosine
distance; O6 selects the lowest validation loss. Persistence and normalized
history averaging use identical histories.

## 5. Feature-prediction results

| Split | Method | MSE ↓ | cosine similarity ↑ |
|---|---|---:|---:|
| validation/O6 | persistence | .0002810 | .9460 |
| validation/O6 | history average | **.0002483** | **.9523** |
| validation/O6 | learned predictor | .0006384 | .8774 |
| official test scenes | persistence | .0005902 | .8867 |
| official test scenes | history average | **.0004862** | **.9067** |
| official test scenes | learned predictor | .0012757 | .7551 |

Training loss fell from .4634 to .1087, but the learned model remained worse
than both non-parametric references. On test it increased MSE by .0006855 and
reduced cosine similarity by .1316 relative to persistence; versus history
averaging the gaps were .0007895 and −.1516. It was below history averaging in
all ten test scenes. Static/background structure dominates the high baseline
similarity, and the bounded learned transition did not add useful forecast
information.

## 6. Detection, localization and false positives

AP, AP50, AP75, AR@100, precision, recall, R20/R40/R70/R100, candidate
coverage and FP/image are unavailable. AOS raw frames do not include raw-frame
person boxes or tracks; official boxes are defined only in virtual integral
coordinates, whose raw-view reprojection remains blocked. Applying those boxes
to raw frames would fabricate supervision. No FCOS threshold, NMS or protected
person test result was used. Consequently this phase supports no claim about
low-visibility recovery, localization, persistent vegetation false positives,
tracking or planning.

## 7. Compute and tracking

The primary MPS run extracted 580 features in 46.37 s and trained in 6.92 s;
total wall time was 54.10 s. The predictor has 173,856 parameters. The final
sampled MPS driver allocation was 1,197,473,792 bytes. The local checkpoint is
703,861 bytes and has SHA-256
`4c994fa453343f349985c96f857624001b41483a7cefc8d481367aed51254616`.
The frozen window manifest hash is
`53f6ed6f6ecbe76d5da68c2d0b9e7a6703f9d008a627e898bb6fd0f0402c3d04`.
Available disk space was about 19 GiB before execution; no large cache was
written. Continuous peak MPS allocation and swap were not recorded by this
bounded runner, so the end sample must not be interpreted as a peak.

Online W&B smoke `bzx0c0h3` verified finite MPS forward/backward execution.
Primary run [`vjbg3zj2`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/vjbg3zj2)
contains five aggregate tables and four native W&B charts. No image, video,
annotation, feature, prediction, checkpoint or dataset was uploaded. Local
records are under
`/Users/canberk/Desktop/LogXY/experiment_tracking/runs/phase16b_dino_wm/`.
The refreshed cumulative export is
`/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261208T225440Z/`:
310 catalogued runs, 100 finished accepted primary runs, 145
registry-referenced run IDs, 323 normalized benchmark rows and zero formula
errors in the verified 26-sheet workbook. Its dedicated `DINO-WM` sheet
retains the three feature metrics rather than misrepresenting them as detector
metrics.

## 8. Interpretation and limitations

The completed result is negative feature-forecast evidence. It does not close
the broader DINO-WM research question: the study is small, uses irregular
one/two-second intervals without action conditioning, predicts only one step,
and lacks person-region evaluation. The original paper's planning result is
outside LogXY's available supervision. Further real-data training requires a
legally usable aerial sequence dataset with actions or at least reliable
cadence, raw-frame person labels and acquisition-disjoint trajectories. The
canonical single-image detector remains the detection reference.

Local outputs:

- `/Users/canberk/Desktop/LogXY/outputs/phase16b_dino_wm_20261208/summary.json`
- `/Users/canberk/Desktop/LogXY/outputs/phase16b_dino_wm_20261208/manifest.json`
- `/Users/canberk/Desktop/LogXY/outputs/phase16b_dino_wm_20261208/temporal_predictor.pt`
- `/Users/canberk/Desktop/LogXY/outputs/phase16b_dino_wm_20261208/visualizations/test_feature_error_map.png`
- `/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261208T225440Z/LogXY_WandB_Benchmark_20261208.xlsx`
