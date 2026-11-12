# Longer LoRA Full-MVR adaptation audit

Date: 2026-11-02
Status: **PREPARED — bounded multi-seed replication; not executed**

## Decision

A long 20-epoch LoRA run is **not justified** by the current evidence. A bounded
four-epoch, three-seed Frozen-versus-LoRA continuation is conditionally
justified as a hypothesis-closing replication. It is the largest experiment
recommended before abandoning longer q/v LoRA adaptation.

The reason is mixed evidence. The existing two-epoch LoRA arm genuinely changed
the DINOv3 backbone features and improved val600 AP75 and R20, but those AP75
gains did not reproduce on the matched holdout1200 consolidation. On holdout,
LoRA improved AP by only 0.0032 and recall by 0.0021 while AP75 fell by 0.0083,
IoU>=0.75 coverage fell by nine GT, and FP/image increased by 0.0183. Longer
training is therefore a testable undertraining hypothesis, not an expected
improvement.

## Verified historical inventory

| Experiment | Backbone adaptation | Head training | Epochs / seed | Key result | Interpretation |
|---|---|---|---|---|---|
| Frozen Full-MVR train5000 | Frozen DINOv3 ViT-S/16 | Fresh Full-MVR FCOS | 20 / 20261012 | val600 AP 0.3623, AP75 0.2675, AR@100 0.4900 | Strongest original frozen initialization; loss declined through epoch 20 |
| Frozen Full-MVR label-efficiency train5000 | Frozen | Fresh Full-MVR FCOS | 20 / 20261012 | val600 AP 0.3353, AP75 0.2169, AR@100 0.4780 | Different deterministic order/initialization; not the selected initialization |
| Matched Frozen continuation | Frozen | Existing trained Full-MVR head updated | 2 / 20261012 | val600 AP 0.3533, AP75 0.2362; holdout AP 0.3628, AP75 0.2741 | Required control for online continuation |
| Matched q/v LoRA continuation | Rank-4 q/v in all 12 blocks, alpha 16, dropout 0.05 | Same head initialization and updates | 2 / 20261012 | val600 AP 0.3652, AP75 0.2722; holdout AP 0.3660, AP75 0.2657 | One seed; val gain did not transfer to holdout AP75 |
| Single-scale LoRA FCOS train400/train5000 | Same rank-4 q/v LoRA | Single-scale FCOS, not Full-MVR | 2 / 20261012 | train5000 val600 AP 0.3587, AP75 0.2379 | Different readout/head; not evidence for longer Full-MVR adaptation |
| ViT-L web/satellite LoRA pilots | ViT-L rank-4 q/v | Single-scale FCOS | 2, train400, short side 336 | Reduced-resolution pilot | Different backbone/resolution; not comparable |

No completed Full-MVR LoRA run exceeds two online epochs. The 20-epoch MVR
runs trained frozen-backbone heads only. There is no multi-seed Full-MVR LoRA
result.

### Exact selected checkpoints

- Initialization: `outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`
- Frozen e2: `outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt`
- LoRA e2: `outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt`

Both matched arms used `facebook/dinov3-vits16-pretrain-lvd1689m`, layers
3/6/9/12, short side 672, batch size 1, accumulation 4, AdamW, head LR 3e-4,
weight decay 1e-4, no scheduler, Smooth L1 LTRB regression with weight 2,
all-cell assignment, focal alpha/gamma 0.75/2, centerness BCE and gradient clip
5. The LoRA arm additionally used LR 1e-4 for 73,728 adapter parameters.

## Optimization evidence

| Arm | Epoch total loss | Box loss | Centerness loss | Classification loss | Steps | Peak MPS | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen e1 -> e2 | 0.616008 -> 0.610457 | 0.012277 -> 0.010165 | 0.590893 -> 0.589591 | 0.000561 -> 0.000536 | 2,500 | 2.33 GiB | 1.37 h |
| LoRA e1 -> e2 | 0.622114 -> 0.615904 | 0.014628 -> 0.012191 | 0.592281 -> 0.590970 | 0.000577 -> 0.000551 | 2,500 | 11.89 GiB | 3.68 h |

Both arms were still descending and had finite gradients with zero clipped
steps. This is weak evidence of remaining optimization opportunity, but not
specific evidence that LoRA will close the localization gap: the Frozen control
also improved, and LoRA retained higher total and box loss.

LoRA did change the representation rather than only the head. Between epochs 1
and 2, all 48 adapter tensors changed, all 24 initially zero B matrices were
nonzero, and the adapter-state delta L2 norm was 0.8298. The head also changed
in both arms (32/32 tensors). Original DINOv3 weights stayed frozen.

## Matched holdout evidence

| Arm | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image | IoU>=.75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen e2 | 0.3628 | 0.8133 | **0.2741** | 0.4823 | 0.8371 | 0.6305 | 0.7758 | **0.3750** | **657/1461** |
| LoRA e2 | **0.3660** | **0.8199** | 0.2657 | **0.4838** | **0.8392** | **0.6452** | **0.7818** | 0.3933 | 648/1461 |

The changes are small and internally inconsistent: low-visibility recall rises,
but high-IoU localization worsens. This does not support an immediate long run.

## Split and independence audit

| Split | Images | Scene folders | Relation |
|---|---:|---:|---|
| train5000 | 5,000 | 258 | Training |
| calibration200 | 200 | 52 | Zero image/scene overlap with train5000 |
| val600 | 600 | 55 | Zero image/scene overlap with train5000; shares 52 scenes with calibration200 |
| scene216 | 216 | 2 | Zero image/scene overlap with train5000, calibration200 and val600 |

The existing holdout1200 is exact-image disjoint but its 50 scene folders
overlap protected manifests and it has been repeatedly examined. It must not be
used for model selection. Scene216 is the only locally retained scene-disjoint
final set, but it contains only two scenes and has already been examined in
augmentation and box-scale studies. Consequently, even a successful longer run
would remain provisional until a fresh scene-diverse test set exists.

## Prepared bounded comparison

This is a clean restart from the same 20-epoch Full-MVR checkpoint for every
arm, not a resume from the historical e2 checkpoints.

- Arms: Frozen Full-MVR and fresh rank-4 q/v LoRA Full-MVR.
- Seeds: 20261012, 20261013 and 20261014.
- Budget: four online epochs per arm; 5,000 optimizer steps per run.
- Shared settings: train5000, short side 672, batch 1, accumulation 4, head LR
  3e-4, AdamW weight decay 1e-4, no scheduler, Smooth L1, all-cell assignment,
  unchanged classification/centerness losses and inference.
- LoRA-only setting: LR 1e-4, rank 4, alpha 16, dropout 0.05, q/v projections in
  all 12 blocks; original backbone remains frozen.
- Checkpoints: save epochs 2 and 4. Epoch 4 is the predeclared primary result;
  epoch 2 is trajectory-only and may not be selected after viewing evaluation.
- Calibration: calibration200 only. For each arm/seed, choose the highest score
  threshold that does not exceed 0.35 FP/image to provide drift margin below the
  0.425 final ceiling. Do not inspect val600, holdout1200 or scene216 while
  selecting thresholds.
- Development evaluation: val600, with image metrics and scene-folder grouped
  paired bootstrap over 55 folders. Its 52-scene overlap with calibration200
  must be disclosed.
- Final secondary evaluation: apply locked epoch-4 checkpoints and thresholds
  once to scene216. Do not tune on it. Report per-scene results rather than a
  misleading narrow scene-bootstrap interval. Exclude holdout1200.
- Report mean, standard deviation and paired seed deltas for AP, AP50, AP75,
  AR@100, recall, R20, R40, FP/image and IoU>=0.75 coverage. Also report R70,
  R100, optimizer stability, latency and peak memory.

### Predeclared decision rules

**GO** only if the mean LoRA-minus-Frozen epoch-4 delta satisfies all of:

1. AP75 >= +0.03 or IoU>=0.75 coverage >= +3 percentage points;
2. AR@100 >= +0.015;
3. R20 >= +0.03, with R40 not worse by more than 0.01;
4. overall AP and recall not worse by more than 0.01;
5. actual FP/image <=0.425 for every seed; and
6. the direction is positive in at least two of three seeds and not contradicted
   on scene216.

Anything less is **NO-GO** for further q/v LoRA epoch scaling. Because scene216
has only two previously examined scenes, passing these criteria supports a new
independent test, not a definitive generalization claim.

## Feasibility and cost

The Mac M4 16 GB can run this configuration, but the LoRA arm is near the memory
limit. Verified peak MPS memory was 11.89 GiB. Abort rather than alter settings
if memory pressure, non-finite loss or destructive clipping occurs.

Observed two-epoch costs imply approximately 2.7 h Frozen + 7.4 h LoRA per
four-epoch seed, or about 30.3 h sequential training for three seeds. Allow
another 4-7 h for online calibration/evaluation. Estimated new storage is
below 5 GiB; 87 GiB physical disk was free at audit time. No conflicting MVR
training process was found.

## Recommendation

Run the bounded three-seed/four-epoch design only if closing the LoRA question
is worth roughly 35 hours of Mac time. Do not run 20 epochs. If the bounded
study is NO-GO, stop q/v-LoRA duration scaling; the next meaningful DINOv3
direction should target localization supervision from a stronger teacher or a
detector family with an explicit high-quality box refinement mechanism, rather
than more epochs of the same FCOS objective.
