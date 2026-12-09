# ForestPersons paired statistical validation

On RGB holdout1200, YOLO11s retained a substantial localization advantage after accounting for variation among released folders. We used the same 10,000 folder draws across all three detectors (seed 20261209), recomputed pooled metrics, and kept all 1,200 images and 1,461 people in the point estimates.

| Model | AP | AP50 | AP75 (95% interval) | AR100 | Locked recall | R20 | R40 | R70 | R100 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | .5710 | .9027 | .6247 [.5693,.6846] | .6373 | .9062 | .7859 | .8818 | .9475 | .9843 | .3367 |
| Frozen MVR | .3628 | .8133 | .2741 [.2195,.3421] | .4823 | .8371 | .6305 | .7758 | .9067 | .9866 | .3750 |
| LoRA MVR | .3660 | .8199 | .2657 [.2059,.3340] | .4838 | .8392 | .6452 | .7818 | .9038 | .9799 | .3933 |

Bonferroni-adjusted paired intervals across the three primary AP75 comparisons were YOLO minus Frozen +.3506 [.2717,.4207], YOLO minus LoRA +.3589 [.2828,.4367], and LoRA minus Frozen −.0083 [−.0328,.0135]. The last comparison leaves the direction uncertain. Omitting each of the 50 folders in turn gave AP75 ranges of .6157–.6350, .2615–.2875 and .2522–.2784 respectively.

## Recall at matched false positives

Each cell gives IoU50 / IoU75 recall. The four achieved FP/image values equalled their column budgets. These descriptive threshold sweeps use holdout labels. Operational thresholds remain those in the locked comparison above.

| Model | .150 | .250 | .350 | .425 |
|---|---:|---:|---:|---:|
| YOLO11s | .8795/.5859 | .8980/.6448 | .9090/.6653 | .9138/.6749 |
| Frozen MVR | .7454/.2074 | .8063/.2827 | .8337/.3457 | .8453/.3771 |
| LoRA MVR | .7584/.1910 | .8015/.2649 | .8350/.3409 | .8460/.3696 |

Normalized partial FROC area through .425 at IoU75 was .5756, .2380 and .2274 respectively. Saved candidate boxes covered 1,012, 657 and 648 people at IoU75. At .425 FP/image, IoU75 R20/R40 was .3812/.6455 for YOLO, .1496/.3000 for Frozen and .1554/.3030 for LoRA. Visibility denominators were 341/330/343/447 for 20/40/70/100%.

## Reproducibility and interpretation

LoRA gained three locked detections over Frozen (recall difference +.0021, paired 95% interval −.0060 to +.0099). The FROC intervals condition on the observed score cutoffs. Achieved FP/image can therefore vary across folder draws.

The [historical pose and season analysis](phase11_pose_season_visibility_robustness_2026-11-19.md) used the same population. Frozen and LoRA each recalled .8543 of 247 lying people and .8026 of 228 standing people. Their sitting recalls were .8408 and .8438 among 986 people. YOLO led both on summer images (1,063 GT), while its fall recall (.7688 across 186 GT) fell below Frozen (.8333) and LoRA (.8441). Winter contributed 212 GT. These subgroup differences also reflect acquisition conditions.

Intervals describe variation across released folders on a previously examined holdout. Physical scene independence and training-seed variation remain unverified. Wall time was 1,415 seconds with 557.4 MiB maximum resident memory.

The analysis directory under `outputs/phase16c1_statistical_validation_20261209/analysis_v2` contains the complete operating points, paired intervals, folder sensitivities, eight figures in PNG and PDF, and cumulative workbook. The repository benchmark directory contains the aggregate numerical tables. The corrected online run was [zrvtirsz](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/zrvtirsz), followed by [aggregate charts and tables](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/l8549m36). The failed run leb2xox2 is excluded.
