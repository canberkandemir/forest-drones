# DINOv3 Full-MVR FCOS tiled inference

Date: 2026-10-26
Status: completed, inference only
Decision: **NO-GO**

## Question and protocol

This experiment tested whether overlapping image tiles improve small or heavily
occluded person detection for the completed Frozen and LoRA Full-MVR FCOS
checkpoints. No model weights changed. Each crop retained the checkpoint's
short-side-672 preprocessing, `sqrt(classification * centerness)` score,
candidate floor 0.001, NMS IoU 0.50, and top-300 behavior.

The predeclared calibration configurations were full image, 2x2 tiles, 3x3
tiles, and full image plus 2x2 tiles. Tile overlap was 20%. Tile-local XYXY
boxes were translated and clipped to the original 1920x1080 image, followed by
global class-agnostic NMS at IoU 0.50 and a final 300-detection limit. Synthetic
tests covered edge coverage, non-square images, translation, clipping, overlap
duplicates, and full/tile merging. A real-image MPS smoke test verified that all
mapped boxes remained inside the source frame.

Calibration used only the existing calibration200 split. It selected 2x2 over
3x3 for both checkpoints and selected a separate confidence threshold for each
configuration and FP budget. Those thresholds were then applied unchanged to
the image-disjoint holdout1200. The splits are not proven scene-disjoint.

## Checkpoints and data

| Item | Identity |
|---|---|
| Frozen checkpoint | `outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt` |
| Frozen SHA-256 | `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796` |
| LoRA checkpoint | `outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt` |
| LoRA SHA-256 | `67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400` |
| Calibration | `calibration200`, 200 images, 252 GT |
| Locked evaluation | `holdout1200`, 1,200 images, 1,461 GT |

## Calibration200 selection at FP/image <= 0.425

| Arm | Configuration | Threshold | Recall | R20 | R40 | FP/image | AP | AP75 | AR@100 | s/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | Full | 0.57 | **0.8849** | **0.7705** | **0.8276** | 0.415 | 0.3959 | 0.2960 | 0.4956 | 0.460 |
| Frozen | 2x2 | 0.77 | 0.4405 | 0.3443 | 0.4310 | 0.385 | 0.1374 | 0.0520 | 0.2996 | 1.829 |
| Frozen | 3x3 | 0.80 | 0.1825 | 0.1639 | 0.1724 | 0.420 | 0.0481 | 0.0204 | 0.1960 | 4.085 |
| Frozen | Full + 2x2 | 0.77 | 0.6825 | 0.5574 | 0.6207 | 0.400 | 0.2758 | 0.1677 | 0.4393 | 2.289 |
| LoRA | Full | 0.57 | **0.8849** | **0.7705** | **0.8103** | 0.405 | 0.3988 | 0.3054 | 0.4984 | 0.477 |
| LoRA | 2x2 | 0.77 | 0.4524 | 0.3934 | 0.3621 | 0.370 | 0.1373 | 0.0489 | 0.2988 | 1.838 |
| LoRA | 3x3 | 0.80 | 0.1667 | 0.1639 | 0.1552 | 0.400 | 0.0453 | 0.0161 | 0.1901 | 4.112 |
| LoRA | Full + 2x2 | 0.77 | 0.6944 | 0.5902 | 0.5862 | 0.385 | 0.2784 | 0.1733 | 0.4548 | 2.315 |

Both tiled configurations were much weaker than full-image inference. The 3x3
path also reached the final 300-output limit on every calibration image, so its
additional scale produced severe ranking/cap pressure rather than useful
high-confidence detections. Per the predeclared rule, 2x2 was locked for
holdout evaluation.

## Locked holdout1200 result

Thresholds below are copied from calibration200. `<=0.425?` is the observed
holdout outcome, not a retuned condition.

| Arm | Configuration | Threshold | Recall | R20 | R40 | Precision | FP/image | AP | AP50 | AP75 | AR@100 | s/image | <=0.425? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen | Full | 0.57 | **0.8480** | **0.6569** | **0.7848** | 0.6984 | 0.4458 | **0.3628** | **0.8133** | **0.2741** | **0.4823** | **0.471** | No |
| Frozen | 2x2 | 0.77 | 0.5086 | 0.3255 | 0.4848 | 0.6286 | 0.3658 | 0.1748 | 0.5039 | 0.0663 | 0.3483 | 1.751 | Yes |
| Frozen | Full + 2x2 | 0.77 | 0.6899 | 0.4223 | 0.6485 | 0.6895 | 0.3783 | 0.2763 | 0.6684 | 0.1708 | 0.4534 | 2.221 | Yes |
| LoRA | Full | 0.57 | **0.8535** | **0.6804** | **0.7939** | 0.6916 | 0.4633 | **0.3660** | **0.8199** | **0.2657** | **0.4838** | **0.466** | No |
| LoRA | 2x2 | 0.77 | 0.5065 | 0.3372 | 0.4848 | 0.6319 | 0.3592 | 0.1775 | 0.5013 | 0.0712 | 0.3533 | 1.794 | Yes |
| LoRA | Full + 2x2 | 0.77 | 0.7098 | 0.4780 | 0.6636 | 0.6997 | 0.3708 | 0.2852 | 0.6722 | 0.1756 | 0.4620 | 2.260 | Yes |

The locked full-image thresholds drifted above the holdout FP limit, exactly as
the previous calibration study warned. Tiled and combined modes meet the limit,
but only at calibration-selected threshold 0.77. Because full-image candidates
retain their original scores when merged, this higher threshold discards many
correct full-image detections. The combined result therefore cannot preserve
the baseline recall.

## Paired detection changes at the locked 0.425-budget thresholds

| Arm | Comparison | Recovered by experiment | Lost from full | Net TP |
|---|---|---:|---:|---:|
| Frozen | 2x2 vs full | 23 | 519 | -496 |
| Frozen | Full + 2x2 vs full | 22 | 253 | -231 |
| LoRA | 2x2 vs full | 29 | 536 | -507 |
| LoRA | Full + 2x2 vs full | 27 | 237 | -210 |

Paired image bootstrap intervals are entirely negative. For LoRA full+2x2,
the overall recall difference is -0.1436 with 95% CI [-0.1639, -0.1234]; the
R20 difference is -0.2013 with CI [-0.2542, -0.1491]. Frozen full+2x2 is also
negative: -0.1582 overall and -0.2342 at visibility 20.

The result is not explained by a benefit concentrated in smaller boxes. Only
three holdout GT boxes are COCO-small. For medium boxes, LoRA full recall is
0.6972 versus 0.5318 for full+2x2; for large boxes it is 0.9136 versus 0.7775.
The combined mode recovers 20 medium and 7 large LoRA detections but loses 85
and 152 respectively.

## Computational cost and limitations

- 2x2 tiling is 3.72x slower than Frozen full inference and 3.85x slower than
  LoRA full inference on this Mac MPS setup.
- Full+2x2 is 4.72x/4.85x slower for Frozen/LoRA.
- Observed tiled peak MPS driver allocation was 2.27 GiB, similar to full
  inference because tiles are processed sequentially.
- The exporter records outputs removed by global NMS **and** the final top-300
  cap together; this count must not be interpreted as pure duplicate count.
- Mac MPS timing must not be extrapolated to Jetson hardware.
- Calibration200 and holdout1200 are exact-image-disjoint but not proven
  scene-disjoint.

## Decision

**NO-GO.** Tiling provides a small number of genuinely complementary
detections, but loses hundreds of full-image true positives under the locked
FP budget, substantially reduces AP/AP75/AR and R20, and costs roughly 4-5x
more latency. The held-out evidence is strongly negative for both checkpoints.
Do not continue tuning this tiled configuration on holdout1200.

## Artifacts

- Geometry/post-processing: `src/forestpersons/mvr_tiling.py`
- Exporter: `scripts/export_dinov3_mvr_tiled_predictions.py`
- Locked analyzer: `scripts/analyze_dinov3_mvr_tiled_inference.py`
- Tests: `tests/test_mvr_tiling.py`
- Outputs: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/tiled_inference_20261026/`
- Canonical analysis: `calibration200_holdout1200_locked_analysis_rerun1/`

The canonical output contains JSON/CSV metrics, holdout predictions, per-GT
paired outcomes, area breakdowns, six recall-versus-FP plots, and 16 real-image
comparison panels.
