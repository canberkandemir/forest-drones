# Phase 5 End-to-End Inference Profiling

**Date:** 2026-11-05
**Status:** **COMPLETED — recommend FP16 mixed-precision inference next**

## Protocol

Both established pipelines were profiled in separate Python processes on a
MacBook Pro with Apple M4 (10 cores), 16 GB unified memory and MPS. The local
environment used macOS 26.3.1, Python 3.13.5, PyTorch 2.9.0 and torchvision
0.24.0. No autocast, quantization, model mutation, cache generation or
training was used.

Each profile used three warm-up images followed by 12 deterministic real
images repeated three times (36 measurements). Stage timings synchronize MPS
after every component. A separate end-to-end pass synchronizes only after
final predictions, avoiding artificial per-stage barriers. Median, p90 and p95
are therefore based on repeated measurements rather than a single run.

### Models

| Pipeline | Checkpoint | Parameters | FP32 parameter footprint |
|---|---|---:|---:|
| ForestPersons Frozen DINOv3 ViT-S/16 + Full-MVR + FCOS | Frozen continuation, SHA `6843d1d5...6796` | 22,520,166 | 85.9 MiB |
| Thermal stride-8 CNN + Frozen DINOv3 Full-MVR + FCOS | train4685, SHA `5954ed65...cc1b` | 22,612,134 | 86.3 MiB |
| Thermal + optional Quality NMS | quality SHA `dd307dbf...3ecc` | 22,622,951 | 86.3 MiB |

Forest inputs were RGB 1920x1080 resized to 1200x672. Thermal inputs were
640x512 grayscale converted to RGB and resized to 832x672. Both use short side
672 and FP32.

## Per-component latency

Median synchronized latency in milliseconds:

| Component | Execution | ForestPersons | Thermal |
|---|---|---:|---:|
| Image loading/decoding | CPU | 10.71 | 2.21 |
| Resize, normalization, device transfer | CPU + MPS transfer | 12.26 | 5.54 |
| DINOv3 backbone | MPS | **403.21** | **211.34** |
| Token extraction/normalization | MPS | 2.08 | 1.64 |
| Full-MVR readout | MPS | 4.39 | 3.45 |
| Stride-8 CNN | MPS | — | 7.37 |
| Context/detail aggregation | MPS | — | 2.69 |
| FCOS head | MPS | 2.86 | 5.62 |
| Decode + original NMS | MPS + CPU materialization | 4.17 | 4.37 |
| Quality scoring + Quality NMS | MPS + CPU materialization | — | 4.04 |

The Forest backbone accounts for **91.7%** of synchronized end-to-end time;
the thermal backbone accounts for **86.5%**. Full-MVR and FCOS together take
only 7.25 ms on ForestPersons. The thermal detail branch, aggregation and FCOS
take 15.68 ms. Head/postprocessing optimization alone therefore has a low
latency ceiling.

Forest is slower mainly because its resized grid is 1200x672 (75x42 = 3,150
patches) versus thermal 832x672 (52x42 = 2,184 patches). This association is
measured; the expected attention-scaling mechanism is an architectural
interpretation.

## End-to-end latency, throughput and memory

| Pipeline | Median | p90 | p95 | FPS | Peak MPS driver allocation |
|---|---:|---:|---:|---:|---:|
| ForestPersons | 436.87 ms | 439.08 ms | 440.20 ms | 2.29 | 2.265 GiB |
| Thermal, original NMS | 241.56 ms | 245.29 ms | 248.66 ms | 4.14 | 1.399 GiB |
| Thermal, Quality NMS | 241.31 ms | 245.25 ms | 247.39 ms | 4.14 | same run-level peak |

Quality NMS shows -0.26 ms median relative to original NMS. This is measurement
noise, not a speedup; its overhead is effectively unmeasurable relative to the
backbone. Forest stage synchronization added 2.84 ms to the median compared
with the minimally synchronized pass. Thermal stage and end-to-end passes were
also separated; the table uses minimally synchronized end-to-end values.

MPS uses a caching allocator, so stage snapshots remain near the run-level
peak after warm-up and cannot identify a unique peak-memory operation. Model
weights account for only about 86 MiB, while observed driver allocation is
1.40–2.27 GiB. The larger Forest input and backbone forward are therefore the
leading activation/workspace hypothesis, but per-operator memory attribution
was not available from the installed tools.

## Correctness and determinism

- Forest instrumented and direct predictions were exactly identical. Direct
  predictions matched the saved reference: 76/76 boxes, maximum coordinate
  delta 6.1e-5 px and score delta 3.0e-8.
- Thermal instrumented and direct outputs were exactly identical for original
  and Quality NMS modes. Against historical files, all 100 predictions match
  order-invariantly within 0.00159 px/6.3e-5 score for original NMS and
  0.00235 px/8.4e-5 for Quality NMS. An index-wise mismatch was caused by
  tied/near-tied candidate ordering, not changed prediction sets.
- Repeated current-run inference was deterministic. No unsupported MPS
  operation or CPU fallback warning occurred.
- A checkpoint-specific correctness test prevents confusing the frozen
  continuation's block-12 hidden state with the canonical final-normalized
  token used by the thermal cache pipeline.

## Optimization opportunities

### Measured findings

1. DINOv3 dominates latency in both pipelines; MVR, FCOS and NMS are not the
   primary compute bottleneck.
2. Quality NMS adds 10,817 parameters and no measurable end-to-end latency.
3. Forest's larger token grid roughly doubles backbone latency and raises peak
   driver allocation by about 0.87 GiB relative to thermal.
4. There is no repeated backbone forward inside either production pipeline;
   layers 3/6/9/12 are collected from one inference.

### Options

- **FP16/BF16:** directly targets the dominant backbone and activation memory;
  it is the lowest-cost next experiment. Attention, LayerNorm, score ordering
  and tiny-box regression require output-equivalence checks.
- **INT8:** the current project has no validated MPS INT8 execution path for
  this ViT. A CPU quantized benchmark would change the execution backend and
  should not be the first comparison.
- **Smaller/distilled backbone:** potentially the largest structural speedup,
  but it requires a new checkpoint/training study and risks the strong visual
  representation the project is testing.
- **Head-only optimization:** cannot materially change end-to-end performance
  while the backbone consumes 86–92% of latency.

## Recommendation

Run **one controlled FP16 mixed-precision inference pilot** next, retaining
FP32 preprocessing outputs, box decoding/NMS and saved checkpoints. Compare
FP32 versus FP16 on identical images and report output deltas, detection
metrics, median/p95 latency and driver memory. BF16 may be a separately labeled
fallback only if the exact MPS operator path is verified. GO should require at
least 15% median latency reduction or 20% peak-memory reduction, no AP/recall
loss above 0.005, no operating-point FP-budget violation, and stable tiny-box
coordinates. Do not begin INT8 or distillation until this low-cost path is
measured.

## Artifacts

- Profiler: `scripts/profile_phase5_inference.py`
- Tests: `tests/test_phase5_profiling.py`
- Raw profiles:
  `outputs/phase5/inference_profiling_20261105/forestpersons.json` and
  `rgbtdroneperson_thermal.json`
- Combined summary: `outputs/phase5/inference_profiling_20261105/summary.json`

Two superseded diagnostic JSON files remain in the same output directory. One
captured a deliberately rejected Forest final-token semantic mismatch; the
other used only an order-sensitive thermal reference comparator. Neither is
used in the reported tables.
