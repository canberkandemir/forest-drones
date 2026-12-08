# Phase 16A.17 — Comprehensive error decomposition

## Scope and method

This phase performed no training and no new backbone inference. It analyzed preserved predictions for seven model/protocol pairs and reused verified historical raw-candidate, thermal, uncertainty, ForestBelongings, POP and folder-isolation evidence. The canonical architecture remains Frozen DINOv3 ViT-S/16 + Full-MVR + shared FCOS.

The exclusive single-class taxonomy uses score-ranked one-to-one matching at IoU 0.50. An unmatched prediction is a duplicate when it overlaps an already-matched GT at IoU≥0.50, a localization error at IoU 0.10–0.50, and background below 0.10. Missed GT is counted separately. Stage-specific losses overlap with this final taxonomy and are therefore reported separately. This is a reproducible TIDE-style diagnostic, not the official TIDE implementation.

## Matched RGB evidence

| Protocol | Model | AP | AP75 | Recall | FP/image | post-NMS IoU50 | post-NMS IoU75 |
|---|---|---:|---:|---:|---:|---:|---:|
| holdout1200 | YOLO11s | .5710 | .6247 | .9062 | .3367 | 1382/1461 | 1012/1461 |
| holdout1200 | Frozen MVR | .3628 | .2741 | .8371 | .3750 | 1356/1461 | 657/1461 |
| holdout1200 | LoRA MVR | .3660 | .2657 | .8392 | .3933 | 1364/1461 | 648/1461 |
| val600 matched 2ep | canonical FCOS | .3427 | .2254 | .8251 | .4233 | 702/749 | 316/749 |
| val600 matched 2ep | U-Net FCOS | .2768 | .1546 | .6929 | .3300 | 682/749 | 262/749 |
| val600 clean-B400 | Frozen MVR | .2088 | .0633 | .6182 | .3967 | 623/749 | 155/749 |
| val600 clean-B400 | YOLO11s | .4171 | .3829 | .7984 | .4317 | 704/749 | 398/749 |

The holdout1200 YOLO–Frozen AP75 gap is accompanied by 355 additional GT with a post-NMS IoU≥0.75 box. Median best IoU was .8316 versus .7148, and median normalized center error .0351 versus .0619. Frozen still covered 1356 GT at IoU≥0.50, only 26 fewer than YOLO, so the dominant matched difference is accurate localization rather than complete candidate absence. LoRA changed AP and recall only slightly and reduced IoU75 coverage by nine relative to Frozen.

At the locked operating points, YOLO/Frozen/LoRA had respectively 1324/1223/1226 correct detections, 15/31/38 duplicates, 164/181/184 localization errors, 225/238/250 background errors and 137/238/235 missed GT. Removing background or duplicate predictions with GT knowledge changed AP75 only modestly (YOLO .6247→.6309; Frozen .2741→.2795; LoRA .2657→.2711). Postprocessing-only FP removal therefore cannot close the localization gap.

## Candidate generation and postprocessing

Raw tensors are available only for the historical Frozen/LoRA holdout analysis. Among final misses, Frozen had 115 NMS losses, 40 top-k losses, 34 threshold rejections and 33 candidates localized below IoU .50; LoRA had 117/35/24/38. No miss lacked every raw overlap candidate under that analysis. For V20, Frozen stage counts were 56 NMS, 23 top-k, 23 threshold and 15 localization; LoRA 59/20/13/17. Thus suppression/ranking matter, but the accurate-box deficit remains substantial. Clean-B400 and U-Net outputs begin after top-300/NMS; their raw stage counts are unavailable and were not reconstructed.

## Visibility and representation

On holdout1200 V20 (341 GT), post-NMS IoU75 coverage was 137 YOLO, 79 Frozen and 83 LoRA; median best IoU was .7202/.6426/.6467. At V40 (330 GT), it was 219/127/124 with median best IoU .8096/.7118/.7081. V20 combines weak geometry with ranking/suppression losses. The U-Net decoder reduced IoU50 coverage 702→682 and IoU75 316→262, while missed GT increased 131→230; its failure was primarily lost usable coverage, not an NMS-only regression.

The recent controlled RGB sets contain only one COCO-small GT, so no broad RGB tiny-person claim is supported. POP is the valid tiny-person stress test: target adaptation raised candidate coverage and recall relative to zero-shot, but tiny recall remained .035; mixed replay preserved source performance without solving tiny targets, and multi-scale/object crops did not improve that .035 ceiling. This supports unresolved spatial representation/domain mismatch rather than a threshold-only explanation.

## Thermal and domain shift

On the historically exposed ForestPersonsIR test1376, Frozen/LoRA achieved AP .3678/.3769, AP75 .2813/.3335, recall .8694/.8662 and FP/image .4397/.5756. Saved post-NMS IoU50/75 coverage was 1423/736 and 1403/788 of 1577 GT. Thermal LoRA improved high-IoU coverage but exceeded the FP budget more severely; sequence076 produced most false positives. These are post-NMS results; raw thermal stages are unavailable.

Released-folder isolation reduced AP .2276→.1453, AP75 .1100→.0491 and recall .6256→.5251 on the same evaluation200, while raw IoU75 coverage fell 131→100 and post-NMS IoU75 59→42. The paired folder-bootstrap recall gap was −.1011, 95% CI [−.1818, −.0258]. The folder is the strongest verified grouping unit, not proven physical-scene identity. POP and SARD remain separate cross-domain failures and are not pooled with ForestPersons.

## Confidence, uncertainty and belongings

The Phase 16A.14 confidence FP AUROC values .9684–.9989 were computed on candidate-floor pools with FP prevalence .727–.987 and labels inherited from score-ranked one-to-one matching. A fresh same-artifact audit found score-ranked labels yield near-random AUROC (.482–.519) when evaluated against the same confidence order, while score-independent geometry labels yield .867–.953. The historical headline remains valid for its original label definition, but its magnitude is sensitive to pool composition, duplicate handling and matching order; it is not evidence that confidence filtering can recover missed GT. Historical filtering also removed correct V20 detections.

ForestBelongings evidence remains bounded: all 60 protected review cases are confirmed false-person detections, but 54 were bulk-labelled, five legacy individual labels and one later correction; they were not 60 independent individual reviews. Overlap with belonging boxes is a noisy proxy, not verified confusion. Phase 10E logistic/MLP silver-label filters did not produce defensible suppression gains on protected evaluation, so background/belonging filtering remains unresolved.

## Intervention matrix

| Intervention | Measured effect | Error interpretation |
|---|---|---|
| LoRA RGB holdout | AP +.0032; AP75 −.0083; recall +.0021; FP +.0183 | no localization solution |
| Full-MVR vs single block | complementary coverage and strongest established DINO representation | useful representation, still below YOLO localization |
| Block 9 | best single RGB block but below Full-MVR | partial representation gain |
| Decoupled FCOS | NO-GO in matched pilot | tower separation did not solve geometry |
| Localization/quality scoring | ranking signals improved selected diagnostics; budget transfer failed or gains were insufficient | ranking is secondary to box quality |
| RGB U-Net | AP75 −.0708; recall −.1322 | reduced candidate coverage |
| Soft-NMS/local consensus/WBF | small AP changes or FP-budget violations | suppression tuning alone insufficient |
| Thermal adaptation/LoRA | stronger thermal AP75; LoRA test FP +.1359 | domain adaptation helps geometry but calibration remains weak |
| Mixed replay | restored source retention; POP tiny recall stayed .035 | mitigates forgetting, not tiny detection |
| Occlusion/visibility training | bounded RGB gains with trade-offs and single-seed evidence | not independently confirmed |
| Scale-aware training | POP tiny recall unchanged or worse | NO-GO for tested variants |
| Thermal preprocessing | gamma improved selected development metrics; protocol-specific | modest input-domain effect |
| Uncertainty filtering | reduced FP for some arms but sometimes removed low-visibility TP | selective deployment only |

Unsupported or differently manifested comparisons are not treated as a common ranking.

## Tracking audit, artifacts and limits

The definitive online aggregate run is `mezj9z6y`: 12 native tables and 12 native charts, aggregate metrics only. The earlier `zxco2t31` run is a superseded partial log from the same saved-prediction analysis. No images, raw predictions, annotations, datasets, features or checkpoints were uploaded.

The Phase 16A.15/16A.16 count discrepancy is a naming error, not 82 newly accepted runs. Export 15 contained 296 catalogued runs, 95 finished accepted primaries, an incorrectly labelled 171 registry tokens and 307 normalized rows. Export 16 contained 306 runs, 98 finished accepted primaries, an incorrectly labelled 177 registry tokens and 310 rows. The ten new catalog entries were Phase 16A.16 runs; only three finished model runs were accepted primaries. Six registry tokens were added, one of which was the numeric date `20261208`, exposing the parser defect. The corrected Phase 16A.17 export separates 308 catalogued runs, 99 finished accepted primaries, 143 registry-referenced run IDs and 317 normalized rows. Workbook `COUNTIF(accepted_primary)` is authoritative for primary-run counts.

The local final output is `$LOGXY_ARTIFACT_ROOT/outputs/phase16a17_error_decomposition_20261208_final`. The tracking snapshot with accepted-run histories is `$LOGXY_ARTIFACT_ROOT/experiment_tracking/exports/20261208T214558Z`; the verified 25-sheet workbook is `$LOGXY_ARTIFACT_ROOT/experiment_tracking/LogXY_WandB_Benchmark_20261208_phase16a17.xlsx`. Its formula scan found zero errors and every sheet rendered. The paired gallery was selected deterministically from both-detected, YOLO-only, DINO-only and both-missed V20 cases and uses original images, GT and saved predictions. Historical galleries cover raw postprocessing, U-Net/canonical, POP adaptation, folder isolation and uncertainty; they were indexed rather than regenerated.

Runtime for the definitive decomposition was 11.1 seconds after W&B initialization on CPU; no model compute or large cache was generated. Scientific limits are protocol heterogeneity, unavailable raw stages for most models, historically exposed thermal/POP tests, one-small-GT RGB controlled subsets, and diagnostic GT-informed oracles.
