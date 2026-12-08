# Phase 16A.15 — Scene-Disjoint Evaluation

**Date:** 2026-12-07
**Status:** completed bounded matched single-seed study

## Historical audit and grouping evidence

The audit distinguished isolation levels instead of treating every held-out image set as scene independent. RGB `holdout1200` is exact-image-disjoint, but all 50 released sequence folders overlap training-side manifests. Historical `scene216` has zero folder overlap with train5000/calibration200/val600/holdout1200, but contains only two released sequence-folder groups and has already been examined. ForestPersonsIR `test1376` is sequence-disjoint from development through sequences 055/076/084, but physical-site identity is unavailable and the test is historically exposed. ForestBelongings and POP use acquisition/scene-disjoint protocols; the AOS integral benchmark has 9,612 paired renderings but only 18 independent scene samples. RGBTDronePerson lacks verified scene IDs and its official validation contained 53 train-near-duplicate pairs.

For ForestPersons RGB, the first released `file_name` path component is the strongest verified grouping unit. It is called a **released sequence folder** here. No verified person/actor identity, flight trajectory or physical location identifier was found, so those relationships were not inferred. Folder names support season, pose and visibility analyses through released annotations; they do not prove physical-scene identity.

## Frozen partitions and leakage audit

Only the 3,000 train5000 images with both final-layer and Full-MVR caches were eligible. The deterministic seed was `20261207`; the frozen partition digest is `7e37a97c...6e1a`.

| Partition | Images | Persons | Groups | V20/V40/V70/V100 | Relation to evaluation |
|---|---:|---:|---:|---:|---|
| Image-disjoint train400 | 400 | 445 | 40 | 137/96/111/101 | 0 images, 40 groups overlap |
| Scene-disjoint train400 | 400 | 445 | 40 | 123/120/109/93 | 0 images, 0 groups overlap |
| Calibration100 | 100 | 119 | 10 | 41/31/27/20 | 0 images, 0 groups overlap with both arms/evaluation |
| Locked evaluation200 | 200 | 219 | 40 | 64/69/37/49 | common evaluation |

The two train arms have the same image and person counts and exactly matched fall/summer/winter image counts (40/350/10). Pose counts are also close (lying/sitting/standing 88/288/69 versus 86/289/70). Group isolation took precedence over exact visibility balance. Exact filenames and image IDs are disjoint across every partition. SHA-256 scanning found zero exact duplicates among the selected 1,100 files. A separate 64-bit grayscale dHash screen found zero scene-train/evaluation candidates at Hamming distance <=2; this screen would only indicate suspected visual similarity, not prove duplication.

All images came from historically available train5000, so evaluation200 is frozen for this experiment but is not claimed to be globally unseen to the research project. Complete DINOv3 pretraining exposure is unknowable.

## Matched training and calibration

Both fresh heads used Frozen DINOv3 ViT-S/16, Full-MVR layers 3/6/9/12, the shared FCOS head, SmoothL1(log1p LTRB), all-cell assignment, seed 20261207, 20 epochs, 8,000 optimizer steps, LR 3e-4 and identical initial hashes (`model 88ae94af...db9f`, `FCOS eed02348...5359`). Each had 923,622 trainable head parameters. The image-disjoint arm trained for 603.4 s at 1.10 GiB peak MPS; the scene-disjoint arm trained for 807.5 s at 1.09 GiB. Final losses were 0.6150 and 0.6305. Cached-head inference was 19.00 and 17.55 ms/image; these timings exclude image decode, DINOv3 and cache generation and are not end-to-end latency.

Thresholds were selected on calibration100 only. Image-disjoint selected 0.62 at 0.420 FP/image; scene-disjoint selected 0.60 at 0.370. No evaluation result changed either threshold.

## Locked matched results

| Training protocol | AP | AP50 | AP75 | AR@100 | Precision | Recall | R20 | R40 | R70 | R100 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Image-disjoint diagnostic | .2276 | .5685 | .1100 | .3959 | .5502 | .6256 | .3594 | .5797 | .8108 | .8980 | .560 |
| Scene-disjoint primary | .1453 | .4558 | .0491 | .3110 | .4873 | .5251 | .2188 | .6232 | .6757 | .6735 | .605 |
| Scene − image | −.0823 | −.1127 | −.0609 | −.0849 | −.0629 | −.1005 | −.1406 | +.0435 | −.1351 | −.2245 | +.045 |

Scene-disjoint retention was 63.9% AP, 44.6% AP75, 78.5% AR@100, 83.9% recall and 60.9% R20. The isolated model gained three R40 true positives but lost nine V20, five V70 and eleven V100 true positives. A 2,000-sample paired bootstrap over the 40 released sequence folders estimated a recall gap of −.1011 (95% interval −.1818 to −.0258). The FP/image gap interval (−.0950 to .1900) includes zero.

Neither calibration threshold respected the 0.425 budget after transfer: image-disjoint moved from .420 to .560 FP/image; scene-disjoint moved from .370 to .605. This is a threshold-transfer failure, not a post-hoc invitation to retune on evaluation200.

## Localization, subgroup and scene analysis

Raw IoU>=.50/.75 GT coverage was 206/131 for image-disjoint and 189/100 for scene-disjoint. Post-top300/NMS saved coverage was 186/59 versus 167/42. Mean best saved-candidate IoU fell .6544→.5992 and score–IoU Spearman fell .2085→.1745. Thus scene isolation affected candidate generation/localization and ranking; NMS/ranking loss remained large in both arms. Paired operating detections contained 97 common GT, 40 image-only GT and 18 scene-only GT.

Pose recall image/scene was lying .7209/.5814 (43 GT), sitting .6463/.5442 (147), and standing .3793/.3448 (29). Season recall was fall .7500/.5500 (20 GT), summer .6073/.5236 (191), and winter .7500/.5000 (8); small denominators preclude broad seasonal claims. COCO-area recall was medium .4051/.3291 (79 GT) and large .7554/.6403 (139). Only one small GT was present and neither model detected it, so small-person generalization is unsupported.

Sequence-folder recall ranged from 0 to 1.0 in both arms. Image-disjoint groups 221 and 337 had zero recall; scene-disjoint group 080 had zero and group 166 had .111. Some easy groups still produced high FP rates, showing scene-specific vegetation false positives rather than a monotonic recall-only difficulty pattern. The local scene table preserves all 40 denominators.

No compatible per-candidate uncertainty values from Phase 16A.14 exist for these newly trained heads, so uncertainty filtering was not transplanted or tuned. Thermal models were not rerun: the aggregate table includes the historical ForestPersonsIR val600 Frozen result (AP .4783, AP75 .3799, recall .9817, FP/image .395) and YOLO zero-shot reference (.6265/.7775/.9750/.755) only; they are not matched to the RGB protocol.

## W&B and local evidence

Online runs: image training [`r83w7j5y`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/r83w7j5y), scene training [`0zcyqu5a`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/0zcyqu5a), matched evaluation [`u2xn00ip`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/u2xn00ip), and aggregate [`cv2v60h4`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/cv2v60h4). The aggregate run contains ten native metric tables and nine native charts. No images, raw predictions, annotations, hashes, caches or checkpoints were uploaded.

Detailed manifests, predictions, group tables and authentic local plots remain under `/Users/canberk/Desktop/LogXY/outputs/phase16a15_scene_disjoint_20261207/`. Visualizations are `analysis/visualizations/matched_examples.png`, `scene_recall_variation.png`, and `visibility_recall.png`.

The refreshed cumulative export is `/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261208T071422Z/`. It contains 296 authenticated W&B runs, 95 finished registry-accepted primary runs, 307 normalized benchmark rows, zero metric discrepancies and a verified 23-sheet workbook at `LogXY_WandB_Benchmark_20261208.xlsx`. The new `Scene Disjoint` sheet was rendered and inspected; all sheets rendered, and the formula-error scan returned zero matches. The prior 22-sheet Phase 16A.14 snapshot remains unchanged.

## Interpretation and limitations

The controlled result is consistent with scene-overlap inflating image-disjoint performance, especially AP75 and V20 recall. It does not prove that overlap alone caused the whole gap: the two train400 arms have unavoidable visibility-composition differences, one seed, limited head capacity and only five evaluation images per released group. The grouping unit is not a guaranteed physical scene, and all source images were historically available. The calibration transfer failure further shows that a fixed FP budget does not generalize automatically across groups.

This phase reports measured generalization evidence without a GO/NO-GO label. It preserves canonical architecture and historical checkpoints and does not reopen localization or uncertainty experiments.

## Validation

Focused partition and group-bootstrap tests passed, followed by the maintained repository suite: 645 passed and 3 skipped in the DINOv3 environment. Python compilation, JSON parsing, CSV column consistency, registry uniqueness, checkpoint SHA-256 verification, credential scanning and `git diff --check` all passed. The cumulative workbook rendered all 23 sheets and its formula-error scan returned zero matches. An initial suite invocation through the activated shell resolved to the base interpreter and failed collection on missing optional packages; rerunning with the explicit `.venv-dinov3/bin/python` interpreter passed and is the authoritative result.
