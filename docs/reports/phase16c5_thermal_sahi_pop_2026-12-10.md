# Phase 16C.5 — Thermal High-Altitude Stride-16 Scale-Limit Test (2×2 SAHI Tiled Inference on POP)

**Date:** 2026-12-10  
**Status:** Completed bounded inference-only causal scale study (zero training; `protected_test900` untouched)  
**Scope:** Unchanged thermal DINOv3 ViT-S/16 + Full-MVR + FCOS checkpoints evaluated on `POP calibration200 → development200` (`1280×1024`, `542` GT: `31` tiny `<32 px`, `459` medium `32–96 px`, `52` large `≥96 px`).

## Research question

On high-altitude thermal datasets (`POP`, `AIResQ`), full-frame inference at `short_side=672` downscales `1280×1024` frames by `0.656×`, shrinking `<32 px` targets below `1–2` ViT-S/16 patches. Earlier tiled inference failed on under-canopy RGB (`ForestPersons`), where people are large. Does **2×2 overlapping SAHI tiling (`20%` overlap, `1.67×` effective pixel zoom)** recover high-altitude thermal detections **without retraining**, isolating DINOv3's stride-16 spatial-resolution limit from domain shift?

## Primary `POP development200` results

All checkpoints are strictly unchanged (`thermal_frozen_source` SHA `62f8b89a...e6650`; `thermal_mixed_1to1` SHA `0dd192ab...db5a94`). Calibration thresholds were selected strictly on `POP calibration200` (`FP/image <= 0.425`) and frozen for `development200`.

| Model | Mode | AP | AP50 | AP75 | AR@100 | Cal Thr | Recall (cal) | FP/img (cal) | Tiny `<32px` Recall (cal) | All IoU50 / IoU75 Cov | Tiny IoU50 / IoU75 Cov | Latency (s/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Zero-shot Frozen | `full_frame` | 0.0498 | 0.1631 | 0.0162 | 0.1166 | 0.61 | 0.1624 | 0.500 | 0.0000 | 0.343 / 0.052 | 0.000 / 0.000 | 0.251 |
| Zero-shot Frozen | `tiled_2x2` | 0.1568 | **0.4136** | 0.0942 | 0.3319 | 0.72 | 0.3561 | 0.705 | 0.0000 | 0.795 / 0.234 | **0.355** / 0.000 | 0.992 |
| Zero-shot Frozen | `full_plus_tiled_2x2` | **0.1591** | 0.4098 | **0.0967** | **0.3328** | 0.72 | **0.3598** | 0.745 | 0.0000 | **0.801 / 0.234** | **0.355** / 0.000 | 1.243 |
| Mixed 1:1 Replay | `full_frame` | 0.2497 | 0.6030 | 0.1477 | 0.3924 | 0.52 | **0.5627** | 0.645 | 0.1613 | 0.827 / 0.301 | 0.613 / 0.032 | 0.257 |
| Mixed 1:1 Replay | `tiled_2x2` | 0.2526 | 0.5979 | 0.1685 | 0.4260 | 0.75 | 0.4834 | **0.450** | **0.1935** | 0.886 / 0.373 | **0.968 / 0.323** | 1.021 |
| Mixed 1:1 Replay | `full_plus_tiled_2x2` | **0.2791** | **0.6302** | **0.1990** | **0.4520** | 0.75 | 0.5185 | 0.455 | **0.1935** | **0.917 / 0.413** | **0.968 / 0.323** | 1.278 |

## Key scientific findings

1. **Zero-shot high-altitude collapse is strongly driven by stride-16 scale mismatch, not pure domain blindness:** Without changing a single weight, `full_plus_tiled_2x2` increased strict zero-shot `AP` **3.19×** (`0.0498 → 0.1591`), `AP75` **5.96×** (`0.0162 → 0.0967`), `IoU≥0.50` coverage from **`34.3% → 80.1%`**, `IoU≥0.75` coverage from **`5.2% → 23.4%`**, and tiny `<32 px` coverage from **`0.0% → 35.5%`**.
2. **Tiling synergizes with domain adaptation (`Mixed 1:1 Replay`):** `full_plus_tiled_2x2` raised `AP` `0.2497 → 0.2791` (`+0.0294`), `AP75` **`0.1477 → 0.1990` (`+34.7%` relative)**, `IoU≥0.75` coverage `30.1% → 41.3%`, tiny `<32 px` `IoU≥0.50` coverage **`61.3% → 96.8%` (`30/31` tiny GT)**, and tiny `<32 px` `IoU≥0.75` coverage **10× (`3.2% → 32.3%`)**, while simultaneously cutting cal-locked `FP/image` from `0.645` to `0.455` (`precision 0.703 → 0.755`).
3. **Remaining tiny-target gap is score ranking + latency trade-off:** Under `Mixed 1:1` + `full_plus_tiled_2x2`, tiny candidate coverage reaches `96.8%` (and fixed-threshold `0.52` tiny recall jumps to `80.6%` at `3.89` FP/img), whereas cal-locked tiny recall is `19.4%` (`thr=0.75`) because tiny targets receive lower confidence scores than larger targets. Tiling costs **`~4.0×` (`tiled_2x2`) to `~5.0×` (`full_plus_tiled_2x2`)** MPS latency (`0.25 s → 1.02–1.28 s/image`, `1.40 GiB` peak MPS).

## Tracking and artifacts

- **Online W&B run:** [`q16xsaps`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/q16xsaps) (`group=phase16c5_thermal_sahi_pop`, aggregate table + 3 native charts; zero datasets, images, predictions, or checkpoints uploaded; browser dashboard rendering unverified).
- **Local outputs:** `/Users/canberk/Desktop/LogXY/outputs/phase16c5_thermal_sahi_pop/` (`aggregate.json`, `summary.csv`, `sahi_pop_scale_comparison.png`, `sahi_pop_operating_and_latency.png`, local `dev200` predictions).
- **Repository artifacts:** `src/forestpersons/thermal_sahi.py`, `scripts/run_phase16c5_thermal_sahi.py`, `tests/test_phase16c5_thermal_sahi.py`, `docs/benchmarks/phase16c5_thermal_sahi_pop_2026-12-10.{csv,json}`.
- **Limitations:** Evaluated on `POP development200` (`protected_test900` untouched); `31` tiny `<32 px` GT is a modest denominator; `FP/image` remained slightly above `0.425` (`0.450–0.455` for mixed replay, `0.705–0.745` for zero-shot) after calibration transfer.
