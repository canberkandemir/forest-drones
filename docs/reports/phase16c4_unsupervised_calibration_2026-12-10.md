# Phase 16C.4 — Unsupervised Per-Sequence and Deployment-Batch Threshold Adaptation

**Date:** 2026-12-10  
**Status:** Completed saved-prediction operational calibration study (zero new training or inference)  
**Scope:** Strictly label-free test-time threshold adaptation across 10 shift cases spanning 4 regimes (`ForestPersonsIR test1376`, `ForestPersons RGB Phase 16A.15 eval200`, `POP Thermal test900`, and `AIResQ 1,988`).

## Research question

Fixed confidence thresholds selected on source calibration splits repeatedly exceeded the `0.425` FP/image budget on unseen sequences (`0/10` shift cases met the budget under `fixed_source`). Can **strictly unsupervised (label-free)** threshold adaptation — using only unlabeled source calibration score distributions and unlabeled target sequence/batch score distributions — stabilize `FP/image` without retraining or touching target labels?

## Evaluated label-free rules

All reference constants were fitted strictly on unlabeled source calibration predictions at the locked source threshold $\tau_{\text{src}}$:

1. `fixed_source`: unchanged historical locked threshold $\tau_{\text{src}}$.
2. `rate_match`: match the source calibration mean alert rate $\rho_{\text{cal}}$ per frame on each unlabeled target group (tie-safe cap at $\lfloor \rho_{\text{cal}} N_{\text{group}} \rfloor$ alerts).
3. `bg_quantile_shift`: shift $\tau_{\text{src}}$ by the change in the 90th percentile of per-image rank-2..rank-10 candidate scores.
4. `bg_logit_shift`: apply the same rank-2..rank-10 90th-percentile shift in logit space.
5. `bg_quantile_plus_rate_cap`: take $\max(\tau_{\text{bg\_quantile}}, \tau_{\text{rate\_match}})$.

## Summary across all 10 shift cases

| Method | Cases `≤ 0.425` FP/img | Mean FP/img | Mean Recall | Mean F1 |
|---|---:|---:|---:|---:|
| `fixed_source` | 0 / 10 | **1.0063** | 0.4393 | **0.3878** |
| `rate_match` | **2 / 10** | 1.3071 | 0.4319 | 0.3590 |
| `bg_quantile_shift` | 0 / 10 | 2.1290 | 0.4435 | 0.3232 |
| `bg_logit_shift` | 0 / 10 | 2.1341 | 0.4440 | 0.3234 |
| `bg_quantile_plus_rate_cap` | **2 / 10** | 1.3028 | 0.4319 | 0.3590 |

### Where unsupervised adaptation succeeded (matched target prevalence)

On **ForestPersons RGB `Phase 16A.15 evaluation200`** (where calibration and evaluation share similar person prevalence, `~1.0` alert/image):

| Case | `fixed_source` Recall / F1 / FP/img | `rate_match` & `bg_quantile+cap` Recall / F1 / FP/img | Budget met? |
|---|---|---|---|
| `rgb_img_disjoint` | `0.6256 / 0.5855 / 0.5600` | `0.5936 / 0.6147 / 0.3700` (`+0.0292` F1, `−0.1900` FP/img) | **Yes (`≤ 0.425`)** |
| `rgb_scene_disjoint` | `0.5251 / 0.5055 / 0.6050` | `0.4886 / 0.5232 / 0.4150` (`+0.0177` F1, `−0.1900` FP/img) | **Yes (`≤ 0.425`)** |

### Why it failed under prevalence and domain shift (mechanistic finding)

On **ForestPersonsIR `test1376`** (`Seq 055 / 076 / 084`), **POP `test900`**, and **AIResQ `1,988`**:

- Source `calibration100` (`Seq 056`) contains multi-person frames yielding a source alert rate of **`1.98–2.20` detections/image**.
- Target sequences with lower person density (`test1376` average `1.15` GT/image, `AIResQ` with `328` empty frames and tiny `<16 px` misses) cannot support `~2.0` alerts/image without forcing `~1.0–2.0` false positives per image.
- Consequently, `rate_match` improved high-density `Seq 055` (e.g., Thermal YOLO FP `0.72 → 0.17`), but **worsened** low-density `Seq 084` (`Frozen` FP `0.13 → 1.00`) and `Seq 076` (`Frozen` FP `0.93 → 1.22`; `LoRA` `1.12 → 1.33`).
- Pure `bg_quantile_shift` / `bg_logit_shift` failed even more severely because fewer true people also lower the rank-2..10 score tail, causing the rule to *lower* the threshold and amplify FPs (e.g., `AIResQ YOLO` FP `1.91 → 7.04`).

## Scientific conclusion

Label-free threshold adaptation is **effective under matched target prevalence** (restoring both RGB `eval200` arms below `0.425` FP/image while raising F1), but **fundamentally non-identifiable under unknown target-prevalence shift**: unlabeled score distributions cannot distinguish *fewer people present* from *downward score drift*. Safe operational deployment across variable-prevalence SAR flights therefore requires either an explicit maximum false-alarm-rate prior paired with calibrated background-only negative flights, or target-domain few-shot calibration.

## Tracking and artifacts

- **Online W&B run:** [`w5upei8m`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/w5upei8m) (`group=phase16c4_unsupervised_calibration`, 4 aggregate tables, 3 native charts; zero datasets, images, predictions, or checkpoints uploaded; browser dashboard rendering unverified).
- **Local outputs:** `/Users/canberk/Desktop/LogXY/outputs/phase16c4_unsupervised_calibration/` (`aggregate.json`, `summary.csv`, `unsupervised_calibration_overview.png`, `ir_test1376_per_sequence_fp.png`).
- **Curated repository artifacts:** `src/forestpersons/unsupervised_calibration.py`, `scripts/run_phase16c4_unsupervised_calibration.py`, `tests/test_phase16c4_unsupervised_calibration.py`, `docs/benchmarks/phase16c4_unsupervised_calibration_2026-12-10.{csv,json}`.
