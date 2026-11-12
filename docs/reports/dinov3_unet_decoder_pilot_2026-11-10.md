# DINOv3 Full-MVR lightweight U-Net decoder pilot

Date: 2026-11-10
Status: **COMPLETED — NO-GO**

## Question and controlled design

Does a learned multi-layer stride-8 decoder improve localization and
low-visibility recall over the shared Frozen DINOv3 Full-MVR-FCOS head?

Both arms used train5000, seed 20261012, AdamW (`lr=3e-4`, weight decay
`1e-4`), Smooth L1 log-LTRB regression, geometric centerness, focal loss,
uniform sample order, two additional epochs and the same trained 20-epoch
Full-MVR checkpoint (`6c12d9...`) as initialization. The preserved October 28
shared continuation is the matched control. Thresholds were selected
independently on calibration200 and applied unchanged to val600. Holdout1200
was not used.

## Decoder architecture

Frozen DINOv3 blocks 3/6/9 and canonical block 12 provide four normalized
`H×W×384` stride-16 grids. The trained Full-MVR readout remains the semantic
bottleneck. The decoder uses:

- Full-MVR bottleneck: 384→128 projection, GroupNorm/GELU and learned 2×
  transposed-convolution upsampling;
- blocks 3/6/9: three independent 384→32 skip projections, each followed by
  GroupNorm/GELU and learned 2× upsampling;
- concatenated 224-channel stride-8 representation, 3×3 fusion to 384 channels,
  GroupNorm/GELU and depthwise 3×3 refinement;
- unchanged shared FCOS classification, Smooth L1 regression and centerness
  predictors operating on the resulting `2H×2W×384` grid.

Only standard PyTorch operations are used. This is a detection adaptation, not
the Dino U-Net segmentation architecture: it omits FAPM, DINO Adapter,
deformable attention and segmentation losses. It also creates no new pixel
detail below the ViT stride; the skip inputs remain same-grid semantic tokens.

## Validation and execution

- Focused decoder plus legacy compatibility tests: **19 passed**.
- Real two-image MPS optimizer smoke: finite forward/backward/loss, 18 positive
  cells, 1.10 GiB peak driver allocation.
- Cached frozen blocks 3/6/9/12: 5,000 train + 200 calibration + 600 val,
  53 GB; one-pass extraction took 2,816 s total for new entries.
- Main training: losses 0.6483→0.6158, 10,000 optimizer steps, 1,082.3 s,
  1.111 GiB peak MPS driver allocation, no non-finite values.
- Online W&B training run:
  <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/kdfgvcab>
- Online W&B evaluation run:
  <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/aagbhasq>
- W&B uploaded scalar metadata/metrics only: zero media and zero artifacts.

## Matched val600 results

Ranked AP/AR use all canonical saved predictions. Operating metrics use each
arm's calibration200-selected nominal 0.425-budget threshold.

| metric | shared control | U-Net decoder | delta |
|---|---:|---:|---:|
| AP | 0.3427 | 0.2768 | -0.0659 |
| AP50 | 0.7842 | 0.6919 | -0.0922 |
| AP75 | 0.2254 | 0.1546 | -0.0708 |
| AR@100 | 0.4810 | 0.4372 | -0.0438 |
| threshold | 0.59 | 0.68 | — |
| Recall | 0.8251 | 0.6929 | -0.1322 |
| R20 | 0.6034 | 0.4713 | -0.1322 |
| R40 | 0.7941 | 0.6353 | -0.1588 |
| R70 | 0.9067 | 0.7772 | -0.1295 |
| R100 | 0.9575 | 0.8443 | -0.1132 |
| FP/image | 0.4233 | 0.3300 | -0.0933 |
| raw IoU≥0.75 GT | 527/749 | 533/749 | +6 |
| post-NMS IoU≥0.75 GT | 316/749 | 262/749 | -54 |

At the locked operating points, the decoder found 16 GT missed by the control
but lost 115 control detections (503 common). Its slightly greater all-cell
high-IoU coverage did not survive candidate ranking/top-300/NMS, and both AP75
and post-NMS accurate coverage deteriorated. The result therefore does not
support a localization or low-visibility benefit.

## Cost

| quantity | shared control | U-Net decoder | change |
|---|---:|---:|---:|
| trainable parameters | 923,622 | 1,867,494 | +102.2% |
| two-epoch training | 822.7 s | 1,082.3 s | +31.6% |
| peak MPS driver memory | 1.099 GiB | 1.111 GiB | +1.2% |
| cached head latency | 10.56 ms/image | 29.43 ms/image | +178.8% |

Latency excludes common frozen-backbone extraction and cache I/O, so it
measures the incremental readout/decoder/head cost rather than end-to-end FPS.
The preserved control was trained earlier from compressed FP16 NPZ caches,
whereas regenerated decoder caches are uncompressed loader-compatible FP16 NPZ;
feature values and training order match, but the training-runtime comparison
also contains cache-I/O differences. The same-cache evaluation latency is the
cleaner measure of decoder overhead.

## Decision

**NO-GO.** The decoder stayed below the FP/image budget but failed every
accuracy criterion: AP75, AP, AR, overall recall, R20/R40 and post-NMS accurate
coverage all regressed, while parameter count and head latency increased
substantially. Do not extend this variant to more epochs, seeds, holdout1200 or
the full Dino U-Net architecture automatically. Preserve the implementation
and negative result; return to evidence-supported directions rather than
another same-grid upsampling variant.

## Post-pilot failure analysis

This follow-up used the saved val600 predictions and the existing raw-grid
diagnostics only. It did not run inference, change a checkpoint or select a new
threshold. Ground-truth matching remained one-to-one at IoU 0.50.

### Verified findings

1. **Feature extraction and tensor alignment are correct.** Blocks 3/6/9/12
   are independently L2-normalized `H×W×384` grids on the same stride-16 patch
   lattice. The decoder validates the layer count, channel count, bottleneck
   shape and all post-upsampling spatial shapes. Focused tests and the MPS
   optimizer smoke passed. There is no evidence of a transposition, coordinate
   or skip-shape bug.
2. **The skip paths are not true spatial-resolution skips.** Every skip starts
   at the same stride-16 grid. Learned transposed convolutions create a
   stride-8 output but cannot recover image detail discarded by ViT patch
   embedding. Thus the implementation is a same-grid semantic decoder, not the
   multi-resolution encoder used by Dino U-Net.
3. **Raw regression geometry was not the primary failure.** Before candidate
   selection, raw IoU>=0.50 coverage was 734/749 for the control and 730/749 for
   the decoder; raw IoU>=0.75 coverage was 527/749 and 533/749. The decoder
   therefore retained essentially the same localization ceiling at the dense
   grid, including six additional high-IoU GTs.
4. **Accurate candidates were lost during candidate scoring/top-300/NMS.** In
   saved postprocessed candidates, IoU>=0.50 coverage fell from 702 to 682 and
   IoU>=0.75 coverage from 316 to 262. The raw-to-saved high-IoU loss was
   211 GTs for the control versus 271 for the decoder. The saved files contain
   50,404 control candidates but only 20,887 decoder candidates at the same
   0.001 floor. The artifacts do not preserve each intermediate stage, so this
   loss cannot be attributed to NMS alone; it combines score filtering,
   top-300 selection and NMS.
5. **The operating-point loss is mostly confidence/ranking, not matching
   conflicts.** At calibration-selected thresholds, the control's 131 false
   negatives comprise 47 GTs with no saved IoU>=0.50 candidate and 84 with a
   valid candidate below threshold. The decoder's 230 false negatives comprise
   67 and 163 respectively; neither arm had a residual one-to-one conflict.
   Calibration200 already showed the same failure (AP 0.3926->0.2896 and recall
   0.8730->0.6984), so val600 threshold transfer is not the cause.
6. **Score-IoU correlation did not worsen, but score separation remained
   inadequate.** Pre-NMS top-300 Spearman changed 0.4095->0.4291 and saved-box
   Spearman 0.1960->0.2314. This small improvement did not compensate for lost
   candidates or the calibration threshold rising from 0.59 to 0.68. At the
   operating points, decoder TP and FP median scores were 0.771 and 0.725,
   compared with 0.775 and 0.662 for the control: TP scores were similar but
   false positives moved closer to true positives.
7. **Low visibility suffered at both availability and confidence stages.** For
   visibility 20, saved IoU>=0.50/0.75 coverage changed 148/46 to 145/42; the
   decoder then missed 29 GTs for unavailable boxes and 63 for below-threshold
   boxes, versus 26 and 43 for the control. For visibility 40, coverage changed
   158/57 to 149/44 and the same miss counts changed 12/23 to 21/41. The effect
   is therefore not merely stricter thresholding.
8. **Small-object evidence is limited but not favorable.** Defining size only
   for this diagnostic by maximum GT side, the 32-64 px subset contained 36
   people. Saved IoU>=0.50 coverage changed 32->30 and IoU>=0.75 coverage 9->10;
   the median valid-box score changed 0.563->0.609. There was only one GT below
   32 px, so no statistically useful conclusion is possible for that bin.

### Supported hypotheses, not proven causes

- Independent normalization of the input token grids, GroupNorm/GELU in every
  branch and final channel-wise L2 normalization may suppress useful relative
  layer/branch magnitudes. No activation ablation was run, so this is a
  hypothesis rather than a confirmed error.
- Applying the trained stride-16 FCOS predictors to a newly learned stride-8
  representation changes the feature distribution and supervision density.
  Two epochs may be insufficient to adapt it, but the broad calibration and
  val600 regressions do not justify extending training without a more specific
  mechanism.
- Transposed-convolution phase artifacts are possible, but saved predictions
  do not establish them and no checkerboard/activation diagnostic was retained.

## Comparison with Dino U-Net

The [paper](https://arxiv.org/abs/2508.20909) and
[official implementation](https://github.com/yifangao112/DinoUNet) describe a
medical **segmentation** system, not a box detector. The following differences
are material:

| component | official Dino U-Net | LogXY lightweight pilot | detection relevance |
|---|---|---|---|
| DINO Adapter | Frozen DINOv3 is coupled to a convolutional spatial-prior module and repeated multi-scale deformable interactions | Frozen block outputs are cached; no image-space adapter or token/spatial-prior interaction | Potentially relevant because it introduces genuine stride-4/8 RGB detail, but it changes feature extraction and cannot use token-only caches |
| spatial scales | Adapter returns learned features at approximately strides 4/8/16/32 | All four inputs begin on one stride-16 grid and are upsampled once | Directly relevant to localization; this is the largest architectural mismatch |
| FAPM | Shared and scale-specific low-rank bases, FiLM modulation, depthwise refinement, squeeze-excitation and residual projection | Fixed 1x1 projections, concatenation, 3x3 fusion and final L2 normalization | A standard-PyTorch adaptation is MPS-compatible, but it cannot create missing spatial detail by itself |
| decoder | Multi-stage nnU-Net decoder with real multi-scale skips and optional deep supervision | One stride-16-to-8 stage feeding FCOS | Multi-stage decoding is useful for dense masks; for boxes, only feature levels consumed by the detector are directly relevant |
| supervision | Pixel masks, Dice/cross-entropy and optional deep-supervision outputs emphasize boundaries | Person boxes with focal classification, Smooth L1 LTRB and centerness | Boundary/segmentation gains cannot be assumed from box supervision; ForestPersons has no person masks |

The official adapter imports compiled MultiScaleDeformableAttention, uses
CUDA autocast and advertises CUDA installation. It is not directly executable
on Apple MPS. The spatial-prior convolutions, FAPM and ordinary U-Net blocks
could be rewritten with Conv2d, GroupNorm, interpolation and depthwise
convolution, but removing deformable interaction would be a new adaptation,
not a faithful paper reproduction. The official ViT-S configuration reports
about 5M active parameters, versus 1.867M trainable parameters in this pilot;
there is no measured MPS latency for the full paper model. It would necessarily
exceed this pilot's 29.43 ms cached-head path and require online RGB processing.
The prior feasibility estimate of roughly 4-7 GiB at batch one remains
analytical, not measured.

## Saved-prediction postprocessing audit

This audit used only the four preserved calibration200/val600 COCO prediction
JSON files and the aggregate raw-grid diagnostics already stored in
`summary.json`. It did not run either model. Both arms use the same 0.001
candidate floor, canonical score, top-300 limit, NMS IoU 0.50, val600 images
and one-to-one IoU 0.50 matching.

### Candidate availability and suppression stages

| val600 stage | shared control IoU50 / IoU75 | decoder IoU50 / IoU75 |
|---|---:|---:|
| decoded full grid | 734 / 527 | 730 / 533 |
| saved after score floor, top-300 and NMS | 702 / 316 | 682 / 262 |
| combined loss before saved output | 32 / 211 | 48 / 271 |

The decoder therefore has no meaningful raw-coordinate advantage: its six
additional raw IoU75-covered GTs become 54 fewer after candidate selection.
The preserved raw diagnostics contain only aggregate all-grid coverage and a
top-300 score/IoU correlation. The saved JSONs contain only final post-NMS
boxes. Consequently, the 211/271 high-IoU losses can be assigned to the
combined scoring/top-300/NMS path, but **cannot be attributed to NMS alone**.
Exact NMS suppression would require a per-image raw-candidate export retaining
candidate IDs, class and centerness scores, top-300 membership and pre/post-NMS
survivor flags for both checkpoints. Those artifacts do not exist.

### Score separation and ranking

Greedy one-to-one matching of all saved boxes at IoU 0.50 gives:

| saved-box score distribution | shared control | decoder |
|---|---:|---:|
| correct boxes, count | 702 | 682 |
| correct score median (Q1–Q3) | 0.762 (0.678–0.810) | 0.746 (0.685–0.801) |
| incorrect boxes, count | 49,702 | 20,205 |
| incorrect score median (Q1–Q3) | 0.166 (0.144–0.208) | 0.316 (0.274–0.387) |
| IoU75-correct score median | 0.786 | 0.769 |
| top-300 score–IoU Spearman | 0.4095 | 0.4291 |
| saved-box score–IoU Spearman | 0.1960 | 0.2314 |

Correlation alone is misleading here: decoder false positives are shifted
much closer to true positives even though the rank correlation rises slightly.
At the calibration-locked operating points, TP/FP medians are 0.775/0.662 for
the control and 0.771/0.725 for the decoder. This explains why the decoder
needs a higher threshold while discarding many more valid candidates.

### Recall versus false positives

The thresholds below were selected on calibration200 and applied unchanged to
val600.

| nominal budget | control recall / actual FP per image | decoder recall / actual FP per image |
|---:|---:|---:|
| 0.15 | 0.6996 / 0.1617 | 0.4766 / 0.1267 |
| 0.25 | 0.7770 / 0.3033 | 0.6101 / 0.2233 |
| 0.35 | 0.7997 / 0.3733 | 0.6649 / 0.2867 |
| 0.425 | **0.8251 / 0.4233** | **0.6929 / 0.3300** |

As a non-deployable upper-bound diagnostic, selecting a threshold directly on
val600 under FP/image <=0.425 gives the decoder threshold 0.664, recall 0.7196,
R20 0.5057, R40 0.6647 and FP/image 0.4217. It remains far below the control's
calibration-locked recall 0.8251, R20 0.6034 and R40 0.7941. This diagnostic is
not adopted because val600 must not become a threshold-tuning set.

Threshold-only postprocessing cannot improve AP or AP75 for a fixed ranked
prediction list: it can only truncate its lower-scored tail and reduce maximum
recall. Recovering AP75 would require better ordering or different NMS
survivors, neither of which can be validated from the final JSONs.

### Visibility and failure decomposition

| saved candidate coverage | control V20 | decoder V20 | control V40 | decoder V40 |
|---|---:|---:|---:|---:|
| GT count | 174 | 174 | 170 | 170 |
| any IoU50 candidate | 148 | 145 | 158 | 149 |
| any IoU75 candidate | 46 | 42 | 57 | 44 |
| locked operating recall | 0.6034 | 0.4713 | 0.7941 | 0.6353 |

The evidence separates the failures as follows:

- **Localization:** only 15 control and 19 decoder GTs lack a raw-grid IoU50
  candidate. Raw IoU75 coverage is also comparable (527/533), so dense-grid
  box geometry is not the decoder's dominant regression.
- **Classification/confidence:** at the operating point, 84 control versus 163
  decoder false negatives have a saved IoU50 candidate below threshold. The
  large upward shift in incorrect-box scores confirms degraded separation.
- **Ranking/top-300/postprocessing:** raw-to-saved IoU50 loss increases 32 to
  48 GTs and IoU75 loss 211 to 271. This is a verified combined-stage failure.
- **NMS specifically:** not measurable from retained artifacts. Claiming an
  NMS-only cause or benefit would require new inference/export and is outside
  this saved-prediction audit.

### Postprocessing decision

**NO-GO.** No confidence threshold meets FP/image <=0.425 while recovering the
decoder to the control's overall, visibility-20 or visibility-40 recall, and
thresholding cannot recover its AP75 deficit. A different top-k/NMS policy is
not supported by the retained evidence because pre-NMS candidate identities
were not saved. Do not run a postprocessing rescue search before DEIMv2; retain
the decoder as a documented negative result.

## Final decoder decision

**NO-GO — stop decoder development.** A concrete paper-faithful test would
require a raw-RGB spatial-prior branch, multi-scale adapter interaction and
substantially more computation. The official interaction operator is
CUDA-only, segmentation supervision is unavailable, and the nearest
MPS-compatible detection analogue (a genuine stride-8 RGB CNN plus frozen MVR
context) has already been tested separately on ForestPersons and was NO-GO.
Consequently there is no sufficiently new, bounded decoder experiment to
recommend. Do not run a normalization-only rescue, longer training, FAPM-only
variant or full Dino U-Net adaptation. W&B remains mandatory if a future,
separately justified training experiment is approved.

Artifacts:

- checkpoint: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/unet_decoder_pilot_20261110/train5000_unet_fcos_e2_seed20261012/dinov3_head.pt`
- metrics/predictions: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/unet_decoder_pilot_20261110/evaluation_calibration200_val600/`
