# Phase 5 FP16 Mixed-Precision Inference Pilot

**Date:** 2026-11-05
**Status:** **COMPLETED NO-GO — MPS FP16 is numerically incompatible with the current pipeline**

## Scope and gate

The pilot reused the established ForestPersons Frozen DINOv3 ViT-S/16 +
Full-MVR + FCOS checkpoint and the full-scale RGBTDronePerson thermal model.
No checkpoint was converted or modified. FP32 box decoding, confidence
materialization and NMS were retained. The predeclared procedure required a
finite, prediction-preserving real-image smoke test before timing or accuracy
evaluation.

Environment: MacBook Pro M4, 16 GB unified memory, macOS 26.3.1, Python
3.13.5, PyTorch 2.9.0, torchvision 0.24.0 and MPS.

## Verified compatibility findings

1. `torch.autocast(device_type="mps", dtype=torch.float16)` did not convert
   the DINOv3 backbone or Full-MVR output; both remained FP32. It converted
   the FCOS outputs to FP16, but all three FCOS tensors contained NaNs.
2. The ForestPersons smoke image consequently produced 0 candidates versus
   61 in the saved FP32 reference. The recorded 1.63 GiB MPS allocation and
   first-pass timings are warm-up/failure diagnostics, not performance
   measurements.
3. Explicitly converting the backbone and input to FP16 made embedding output
   finite but transformer hidden state 1 and every checked later state 0%
   finite.
4. Keeping all 25 DINOv3 LayerNorm modules in FP32 did not fix the explicit
   FP16 path: hidden state 0 remained finite and hidden state 1 was entirely
   non-finite. This rules out a simple normalization-only mixed-precision
   remedy.
5. Prediction validation was hardened so an empty output cannot pass merely
   because a loop over zero boxes is vacuously finite. It also records
   intermediate finite-state diagnostics. Three focused tests pass.

The same DINOv3 backbone is shared by the thermal pipeline. The common
backbone gate failed before a valid FP16 detector existed, so thermal timing
and accuracy evaluation were not launched. Running full val600/val1172 after
this failure would produce invalid metrics.

## Matched benchmark and accuracy

No valid FP16 benchmark exists. Therefore latency, FPS, memory reduction, AP,
AP50, AP75, AR@100, recall, R20/R40, tiny-object recall and FP/image are
**not reported** for FP16. The FP32 reference remains:

| Pipeline | Median latency | FPS | Peak MPS driver memory |
|---|---:|---:|---:|
| ForestPersons | 436.87 ms | 2.29 | 2.265 GiB |
| Thermal, original NMS | 241.56 ms | 4.14 | 1.399 GiB |
| Thermal, Quality NMS | 241.31 ms | 4.14 | same run-level peak |

## Decision

**NO-GO for FP16 inference on the current PyTorch/MPS implementation.** The
pilot fails numerical correctness before the speed and accuracy gates. No
threshold recalibration, BF16, INT8 or distillation was attempted.

The next optimization should be a separately approved backend/precision
feasibility study, not an FP16 accuracy run. A smaller/distilled backbone is
the most direct architectural route because DINOv3 accounts for 86–92% of
measured latency, but it requires a new controlled model study. INT8 should
only be considered after verifying a supported execution backend; changing
from MPS to CPU would require a separately labeled benchmark.

## Artifacts

- Pilot implementation: `scripts/run_phase5_fp16_pilot.py`
- Focused tests: `tests/test_phase5_fp16.py`
- Failed-gate smoke artifact:
  `outputs/phase5/fp16_inference_pilot_20261105/forest_smoke.json`
- FP32 reference report:
  `docs/reports/phase5_end_to_end_inference_profiling_2026-11-05.md`
