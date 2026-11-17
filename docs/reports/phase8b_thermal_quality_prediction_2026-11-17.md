# Phase 8B — learned thermal localization-quality prediction

Date: 2026-11-17
Status: **COMPLETED — exploratory development evaluation**

## Scope and leakage controls

This phase tests whether an inference-time estimate of candidate IoU improves
ranking and NMS for the preserved ForestPersonsIR thermal detectors. Detector
weights and box coordinates were unchanged. The frozen protocol is
`configs/forestpersons_ir_phase8b_quality_protocol_20261117.json`, SHA-256
`890a37f2e15c7e1a8e60cc652f3fcbb871282a119d16d4204ab836328b71c313`.

| Detector | Checkpoint SHA-256 | Historical threshold |
|---|---|---:|
| train1000 Frozen Full-MVR FCOS | `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650` | 0.61 |
| train3000 q/v-LoRA Full-MVR FCOS | `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383` | 0.58 |

Each predictor uses 480 fit and 120 sequence-disjoint monitor images. Monitor
sequences are 059/069; fitting uses the remaining eligible training sequences.
Sequence056 tune50 alone selects alpha and threshold. Val600 sequences
052/073/077 are exploratory evaluation only. Locked sequences055/076/084 were
not read or accessed.

Frozen candidates come from train3000 minus train1000 and are detector-out-of-
sample. LoRA candidates come from train3000 and are detector-in-sample, although
predictor fit and monitor sequences are disjoint. This limits LoRA
generalization claims.

## Candidates and models

The canonical pre-NMS top-300 pool is replayed from corrected Phase 8 all-grid
exports. Thirteen inference-only features are used: class logit, centerness
logit, canonical score, normalized center/width/height, log-area, log-aspect
ratio, maximum neighbor IoU, normalized IoU>=0.5 neighbor count, maximum
neighbor score and score margin. GT is used only to define the soft target:
maximum IoU with any person GT. This is a joint objectness/localization target.

Training retains all target-IoU>=0.10 candidates and up to three highest-score
backgrounds per informative candidate. A 14-parameter linear model and a
13→32 GELU→1 MLP with 481 parameters use soft-target BCE for ten epochs.
Quality score is `base_score * predicted_quality**alpha`; alpha in
{0.25, 0.5, 1.0} is selected on tune50.

## Predictor diagnostics

| Detector | Predictor | Monitor Pearson | Spearman | MAE | MSE | IoU75 AUROC | Inversion accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen | Linear | 0.9210 | 0.6255 | 0.1147 | 0.0183 | 0.9849 | 0.3137 |
| Frozen | MLP | **0.9544** | 0.6254 | **0.0258** | **0.0044** | 0.9842 | **0.4061** |
| LoRA | Linear | 0.9535 | 0.6792 | 0.0984 | 0.0128 | 0.9886 | 0.3748 |
| LoRA | MLP | **0.9708** | **0.6797** | **0.0216** | **0.0031** | **0.9893** | **0.4949** |

On exploratory val600, MLP Pearson/Spearman are 0.9016/0.5269 Frozen and
0.9155/0.5808 LoRA. Standalone MLP quality corrects 35.60%/41.32% of baseline
confidence inversions, but the selected combined objectness-quality scores
correct only 13.03%/7.75%. Global IoU regression therefore does not imply
reliable choice within a local NMS competition group.

## Val600 benchmark

AP/AR use complete ranked outputs; operating metrics use calibration-selected
thresholds. The FP budget is 0.425/image.

### Train1000 Frozen

| Method | Thr. | AP | AP75 | AR100 | Recall | FN | R20/R40 | FP/img | Post IoU75 | Duplicate/background FP | Post ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical hard | 0.61 | 0.5435 | 0.5622 | 0.6372 | 0.9933 | 4 | 1.0000/1.0000 | **0.2250** | 442 | 6/129 | 0.085 |
| Gaussian base | 0.57 | 0.5460 | 0.5652 | 0.6627 | 0.9967 | 2 | 1.0000/1.0000 | **0.3433** | 498 | 0/206 | 8.620 |
| Linear quality + hard | 0.30 | 0.5500 | 0.5662 | 0.6360 | 0.9983 | 1 | 1.0000/1.0000 | **0.3900** | 437 | 19/215 | 2.376 |
| MLP quality + hard | 0.23 | **0.5520** | **0.5740** | 0.6328 | 0.9933 | 4 | 0.9953/1.0000 | **0.3683** | 433 | 29/192 | 2.445 |
| MLP quality + Gaussian | 0.17 | 0.5614 | 0.5955 | **0.6848** | 0.9950 | 3 | 1.0000/1.0000 | 0.5250 | 494 | 49/266 | 4.282 |

MLP+hard improves AP by 0.0084 and AP75 by 0.0117 within the pooled budget,
but does not improve recall, loses one R20 TP, and retains nine fewer IoU75 GT.
Its gain is ranking, not extra accurate-box coverage. MLP+Gaussian has the
largest ranking gain but fails budget transfer.

### Train3000 LoRA

| Method | Thr. | AP | AP75 | AR100 | Recall | FN | R20/R40 | FP/img | Post IoU75 | Duplicate/background FP | Post ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical hard | 0.58 | 0.5780 | 0.6095 | 0.6605 | 0.9983 | 1 | 1.0000/1.0000 | **0.3650** | 461 | 10/209 | 0.085 |
| Gaussian base | 0.51 | 0.5791 | 0.6176 | 0.6795 | 1.0000 | 0 | 1.0000/1.0000 | 0.5850 | 508 | 0/351 | 8.272 |
| Linear quality + hard | 0.40 | 0.5860 | 0.6263 | 0.6607 | 1.0000 | 0 | 1.0000/1.0000 | 0.4717 | 461 | 17/266 | 2.712 |
| MLP quality + hard | 0.36 | **0.5890** | 0.6319 | 0.6627 | 1.0000 | 0 | 1.0000/1.0000 | 0.5517 | 463 | 22/309 | 2.496 |
| Linear quality + Gaussian | 0.33 | 0.5887 | **0.6335** | **0.6855** | 1.0000 | 0 | 1.0000/1.0000 | 0.6650 | 511 | 6/393 | 9.915 |

Learned scores improve LoRA AP/AP75, but every learned operating point exceeds
0.425 FP/image; the smallest overshoot is linear+hard at 0.4717. Together with
detector-in-sample fitting, this prevents an operational replacement claim.

## Sequence, runtime and tracking

Frozen MLP+hard changes AP75 on 052/073/077 from
0.4980/0.5647/0.6386 to 0.4803/0.5995/0.6710; sequence052 FP/image rises
0.435→0.680. LoRA MLP+hard changes AP75 from 0.5252/0.6010/0.7424 to
0.5576/0.5975/0.7614, with FP/image 1.010/0.445/0.200. Sequence052 remains
the main transfer failure.

Feature construction took about one second per 480-image set. Each predictor
fit took 7–9 seconds. Predictor-only peak MPS allocation was about 57–59 MiB;
detector export peak remained 1.43 GiB. Quality+hard adds roughly 2.3–2.7
ms/image versus inherited 265–278 ms detector medians.

Final online W&B runs are candidate exports `kh6kgcua`/`7p2kypi6` and quality
analyses `2zwhd3zy`/`pai56s5h`, Frozen/LoRA. They uploaded no media or
artifacts. Local checkpoints, summaries, CSVs and compressed predictions are
under `outputs/forestpersons_ir/phase8b_thermal_quality_20261117/` and remain
outside Git.

Focused quality/NMS/W&B tests passed 14/14. The complete maintained `tests/`
suite passed 442 with three skips. An unrestricted repository-root pytest
collection remains unsupported because the preserved vendored DEIMv2 test
requires TensorBoard and the two exploratory root scripts require Ultralytics;
no package was installed to alter those historical environments. Python
compilation, JSON/CSV parsing and `git diff --check` passed.

## Conclusion

Learned quality can outperform historical hard-NMS ranking for Frozen on this
development split: MLP+hard raises AP/AP75 inside the pooled budget. The effect
is modest, sequence-dependent, and does not recover more IoU75 coverage. LoRA
ranking gains fail the operating budget and have an in-sample fitting caveat.

Keep historical hard NMS and Phase 5 thresholds as operational references.
The only justified continuation is a genuinely untouched thermal acquisition,
an out-of-sample LoRA quality pool, and more representative calibration. Do not
tune again on val600 or interpret the oracle ceiling as deployable recovery.
