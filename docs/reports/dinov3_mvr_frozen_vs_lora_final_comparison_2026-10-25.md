# Frozen Full MVR versus LoRA Full MVR on ForestPersons val600

Date: 2026-10-25
Status: completed, saved-artifact verification and offline paired analysis
Scope: selected ForestPersons val600 pilot (600 images, 749 annotated people), not the official full validation split

## Question and decision

This experiment asks whether adapting DINOv3 ViT-S with rank-4 q/v LoRA improves a Full-MVR FCOS detector relative to keeping the same DINOv3 backbone frozen.

**Decision: INCONCLUSIVE.** LoRA produces a consistent but modest numerical advantage in AP (+0.0119), AP75 (+0.0360), and 20%-visibility recall at every reported FP budget. At the primary 0.425 FP/image budget it gains only 2 net true positives overall, improves R20 by 0.0287, but lowers R40 by 0.0118 and R70 by 0.0104. Because this is one seed, a two-epoch continuation rather than scratch training, and the operating thresholds were selected separately on the repeatedly inspected val600 set, the evidence is insufficient for a general LoRA superiority claim. The result justifies replication, not a new architecture or a production decision.

## Verified artifacts

| Item | Path / identity |
|---|---|
| Backbone | `facebook/dinov3-vits16-pretrain-lvd1689m` |
| Frozen checkpoint | `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt` |
| Frozen SHA-256 | `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796` |
| LoRA checkpoint | `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt` |
| LoRA SHA-256 | `67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400` |
| Shared initial head SHA-256 | `167e8aeec73c6cb69904779cf740f95cfdba1097726e4031e54be5cda516520a` |
| train5000 manifest SHA-256 | `b791d5ca623f4c1c8538317ad028a3528be1564f3878308659649cc378c5a424` |
| Validation manifest | `$LOGXY_ARTIFACT_ROOT/outputs/subsets/forestpersons_val_600_seed20261010_manifest.json` |
| Original evaluation | `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012/` |
| Paired analysis | `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/frozen_vs_lora/error_analysis_val600_seed20261012_20261025_final/` |

The two checkpoints strict-match on experiment identity, shared initialization, manifest, completed epoch, optimizer-step count, and per-epoch image-order hashes. A split-qualified filename audit found 0 train5000/val600 filename overlaps. Raw numeric image IDs overlap across official split JSONs and were therefore not used as cross-split identity.

## Matched training protocol

Both arms continued the same already-trained Full-MVR head for two online epochs over train5000 at short side 672, batch size 1 and gradient accumulation 4. Both used seed 20261012, AdamW, head LR `3e-4`, weight decay `1e-4`, focal alpha/gamma `0.75/2`, box-loss weight `2`, and gradient clipping `5`. Both completed 2,500 optimizer steps and used DINOv3 layers 3, 6, 9, and 12.

- Frozen arm: original backbone frozen; Full-MVR/FCOS trainable (923,622 parameters).
- LoRA arm: original backbone frozen; fresh rank-4, alpha-16, dropout-0.05 adapters on `q_proj` and `v_proj` in all 12 blocks, plus Full-MVR/FCOS trainable (997,350 parameters; 73,728 adapter parameters).

Frozen training took 4,916 s (1.37 h) and peaked at 2.33 GiB MPS driver memory. LoRA took 13,232 s (3.68 h) and peaked at 11.89 GiB. Loss fell from 0.6160 to 0.6105 for Frozen and from 0.6221 to 0.6159 for LoRA.

## Evaluation protocol

- Same 600 val images and 749 GT people for both arms.
- Independent x/y resizing scales; boxes restored to original image coordinates.
- FCOS decoding with confidence candidate floor 0.001, NMS IoU 0.50, top-300 detections.
- Custom detection: one-to-one IoU-greedy matching at IoU 0.50, matching the established project evaluator.
- COCO AP uses IoU 0.50:0.95 and AR@100.
- Each model's threshold is chosen separately from the same fixed sweep without exceeding each FP budget.
- Threshold selection occurred on val600 and is **exploratory**, not held-out calibration.

Saved prediction files contain post-NMS/top-300 candidates only. Their effective minimum scores are 0.0992 (Frozen) and 0.0950 (LoRA), despite the requested 0.001 floor. Error analysis therefore cannot diagnose candidates removed before NMS/top-k or lower-score raw candidates.

## Main results

| Model | AP | AP50 | AP75 | AR@100 | sec/image | Peak eval MPS |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Full MVR | 0.3533 | 0.8082 | 0.2362 | 0.4846 | 0.4329 | 2.30 GiB |
| LoRA Full MVR | **0.3652** | **0.8144** | **0.2722** | **0.4873** | 0.4393 | 2.35 GiB |

LoRA changes are +0.0119 AP, +0.0062 AP50, +0.0360 AP75, and +0.0027 AR@100. Inference latency rises by about 1.5%; observed evaluation memory rises by about 48 MiB.

### Matched false-positive budgets

| Budget | Arm | Threshold | TP | FP | FN | Recall | Precision | R20 | R40 | R70 | R100 | FP/image |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.150 | Frozen | 0.70 | 527 | 84 | 222 | 0.7036 | 0.8625 | 0.4483 | 0.6471 | 0.7927 | 0.8774 | 0.1400 |
| 0.150 | LoRA | 0.70 | 543 | 84 | 206 | **0.7250** | **0.8660** | **0.4885** | 0.6412 | **0.8187** | **0.9009** | 0.1400 |
| 0.250 | Frozen | 0.64 | 589 | 146 | 160 | 0.7864 | **0.8014** | 0.5460 | **0.7471** | **0.8808** | 0.9292 | 0.2433 |
| 0.250 | LoRA | 0.65 | 589 | 149 | 160 | 0.7864 | 0.7981 | **0.5575** | 0.7353 | 0.8756 | **0.9340** | 0.2483 |
| 0.350 | Frozen | 0.60 | 624 | 209 | 125 | 0.8331 | 0.7491 | 0.5977 | **0.8118** | **0.9223** | 0.9623 | 0.3483 |
| 0.350 | LoRA | 0.61 | 624 | 201 | 125 | 0.8331 | **0.7564** | **0.6207** | 0.7941 | 0.9119 | **0.9670** | 0.3350 |
| 0.425 | Frozen | 0.58 | 637 | 250 | 112 | 0.8505 | 0.7182 | 0.6264 | **0.8353** | **0.9326** | 0.9717 | 0.4167 |
| 0.425 | LoRA | 0.59 | 639 | 240 | 110 | **0.8531** | **0.7270** | **0.6552** | 0.8235 | 0.9223 | **0.9764** | 0.4000 |

## Paired error analysis at the 0.425 budget

| Outcome | GT count |
|---|---:|
| Detected by both | 628 |
| LoRA only | 11 |
| Frozen only | 9 |
| Missed by both | 101 |

Visibility breakdown of the model-specific detections:

| Visibility | LoRA only | Frozen only | Net LoRA |
|---:|---:|---:|---:|
| 20 | 7 | 2 | +5 |
| 40 | 2 | 4 | -2 |
| 70 | 1 | 3 | -2 |
| 100 | 1 | 0 | +1 |

The 2-net-TP overall gain is therefore not a uniform improvement. It is mainly a redistribution toward 20%-visible people. Frozen has 45 saved-candidate localization misses and 67 confidence misses; LoRA has 47 and 63. This does not support the claim that LoRA reduced the count of localization misses at the selected operating point. The large AP75 gain instead indicates better high-IoU confidence ordering over the complete ranked prediction set. LoRA also produces 10 fewer false positives at the primary operating point.

The final analysis directory contains:

- `analysis_summary.json`
- `per_gt_comparison.csv`
- `per_image_comparison.csv`
- `false_positives.csv`
- `visualization_index.csv`
- 12 side-by-side real-image visualizations

## Broader benchmark context

| Model | Split/protocol | AP | AP50 | AP75 | AR@100 | Recall | R20 | FP/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s fine-tuned train5000 | val600, conf 0.05 | 0.5541 | 0.8941 | 0.5687 | 0.6339 | 0.9039 | 0.7701 | 0.3467 |
| DINOv3 LoRA + single-scale FCOS train5000 | val600, conf 0.55 | 0.3587 | 0.8139 | 0.2379 | 0.4704 | 0.8465 | 0.6667 | 0.4167 |
| Frozen Full MVR continuation | val600, matched <=0.425 budget | 0.3533 | 0.8082 | 0.2362 | 0.4846 | 0.8505 | 0.6264 | 0.4167 |
| LoRA Full MVR continuation | val600, matched <=0.425 budget | 0.3652 | 0.8144 | 0.2722 | 0.4873 | 0.8531 | 0.6552 | 0.4000 |
| Selective Fusion B | **holdout1200**, frozen operating point | 0.5510 | 0.8762 | 0.6088 | 0.6260 | 0.9185 | 0.8035 | 0.3533 |

Selective Fusion B is reference context only: it uses a different 1,200-image holdout, 1,461 GT instances, and frozen fusion protocol. Its values must not be ranked directly against val600 rows.

## Reproduction commands

The completed model evaluation command is preserved for reproducibility; it should not be rerun into the existing output directory:

```bash
ROOT="$LOGXY_ARTIFACT_ROOT"
PYTHONPATH="$LOGXY_REPO/src:$LOGXY_REPO" "$ROOT/.venv-dinov3/bin/python" \
  "$LOGXY_REPO/scripts/evaluate_dinov3_lora_mvr_fcos.py" \
  --root "$ROOT/data" \
  --manifest "$ROOT/outputs/subsets/forestpersons_val_600_seed20261010_manifest.json" \
  --frozen-checkpoint "$ROOT/outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt" \
  --lora-checkpoint "$ROOT/outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt" \
  --output-dir "$ROOT/outputs/dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012" \
  --device mps
```

The offline paired analysis is reproducible without model inference:

```bash
ROOT="$LOGXY_ARTIFACT_ROOT"
PYTHONPATH="$LOGXY_REPO/src:$LOGXY_REPO" "$ROOT/.venv-dinov3/bin/python" \
  "$LOGXY_REPO/scripts/analyze_dinov3_mvr_frozen_vs_lora.py" \
  --data-root "$ROOT/data" \
  --train-manifest "$ROOT/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
  --val-manifest "$ROOT/outputs/subsets/forestpersons_val_600_seed20261010_manifest.json" \
  --frozen-predictions "$ROOT/outputs/dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012/frozen_predictions_coco.json" \
  --lora-predictions "$ROOT/outputs/dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012/lora_predictions_coco.json" \
  --output-dir "$ROOT/outputs/dinov3_mvr/frozen_vs_lora/error_analysis_val600_seed20261012_20261025_final"
```

## Limitations and next defensible action

1. val600 is selected, repeatedly inspected, and used for threshold selection.
2. There is only one training seed; no paired uncertainty estimate establishes significance.
3. Both arms are continuations from a previously trained MVR head, not independently trained from matched random initialization.
4. The Frozen control still updates MVR/FCOS while LoRA updates MVR/FCOS plus adapters; the result isolates adapter availability during the continuation, not total pretraining history.
5. Saved candidates are post-NMS/top-300 and cannot support pre-NMS failure attribution.

The next experiment should be a predeclared replication with at least two additional seeds and scene-grouped held-out evaluation/calibration. Until that succeeds, preserve the LoRA result as promising evidence but do not claim a validated general improvement.
