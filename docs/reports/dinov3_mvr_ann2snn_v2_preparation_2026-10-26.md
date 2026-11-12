# DINOv3 MVR-FCOS hybrid ANN2SNN V2 preparation

Date: 2026-10-26
Status: **COMPLETED — NO-GO**

## Audit outcome

Two distinct spiking research lines already exist and must not be conflated:

1. The compact DTSS Spiking Transformer detector was trained directly as an
   SNN. Its train5000 result was weak and its learned masks did not skip dense
   eager-PyTorch computation. It is not an ANN2SNN conversion.
2. The completed DINOv3 Full-MVR hybrid conversion transferred the trained ANN
   weights and replaced six MVR ReLU sites with calibrated deterministic IF
   rate coding. DINOv3, residual normalization, FCOS GroupNorm/GELU towers,
   classification, centerness, box regression, decoding, and NMS remained
   analog. It evaluated ANN and T=4/8/16 on val600.

The completed val600 result must not be repeated unnecessarily:

| Mode | AP50 | Recall | R20 | FP/image | Head latency |
|---|---:|---:|---:|---:|---:|
| ANN | 0.8162 | 0.8077 | 0.5862 | 0.3183 | 13.0 ms/image |
| T=4 | 0.7622 | 0.7156 | 0.4425 | 0.2700 | 23.2 ms/image |
| T=8 | 0.8002 | 0.7891 | 0.5632 | 0.2967 | 31.1 ms/image |
| T=16 | 0.8083 | 0.7997 | 0.5862 | 0.2933 | 49.1 ms/image |

These were dense MPS simulations. Spike activity did not establish energy
savings.

## V2 scope

V2 reuses the same trained frozen-DINOv3 Full-MVR FCOS checkpoint and the same
partial conversion contract. It adds a leakage-aware benchmark for unchanged
ANN and fixed IF conversion at T=1, T=2, and T=4.

The evaluator uses calibration200 to estimate per-site activation thresholds,
select each mode's operating threshold at FP/image budgets
0.15/0.25/0.35/0.425, and then applies those thresholds unchanged to
holdout1200. It exports ranked COCO predictions, AP/AP50/AP75/AR@100,
visibility recall, TP/FP/FN, actual holdout FP/image, head and end-to-end
latency, peak MPS driver memory, mean spike activity, and paired per-GT
ANN-only/SNN-only detections.

The evaluator refuses to overwrite its output directory and rejects a non-MVR
checkpoint. It verifies that the readout still exposes exactly the six ReLU
sites required by the converter. Conversion state is reset before each image.
The original checkpoint is never modified.

## Verified calibration200/holdout1200 results

The benchmark completed using the checkpoint SHA-256
`6c12d9b4d19eb42808ba2550065d5605f96901ad38b88abbf9e429b013e3b6d9`.
Activation thresholds and score thresholds were selected on calibration200;
the resulting thresholds were then applied unchanged to holdout1200. The table
uses the calibration-selected 0.425-target operating point and reports its
actual holdout false-positive rate.

| Mode | Threshold | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | Precision | FP/image | Head ms | End-to-end ms | Spike activity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANN | 0.59 | 0.3571 | 0.7997 | 0.2524 | 0.4782 | 0.8248 | 0.6012 | 0.7758 | 0.6973 | 0.4358 | 7.68 | 445.49 | n/a |
| SNN T=1 | 0.48 | 0.0035 | 0.0164 | 0.0005 | 0.1574 | 0.0253 | 0.0088 | 0.0121 | 0.0747 | 0.3817 | 15.95 | 453.76 | 0.000227 |
| SNN T=2 | 0.55 | 0.0579 | 0.2058 | 0.0170 | 0.2305 | 0.2341 | 0.0821 | 0.1667 | 0.4207 | 0.3925 | 18.36 | 456.17 | 0.004205 |
| SNN T=4 | 0.55 | 0.2847 | 0.7051 | 0.1600 | 0.4110 | 0.7262 | 0.4751 | 0.6212 | 0.6999 | 0.3792 | 22.25 | 460.06 | 0.013915 |

The ANN threshold selected for the nominal 0.425 calibration budget produced
0.4358 FP/image on holdout and therefore did not satisfy the holdout budget.
Its next conservative calibration-selected point (threshold 0.61) achieved
recall 0.8084, R20 0.5660, and 0.3525 FP/image. T=4 still remained lower at
recall 0.7262 and R20 0.4751 while using 0.3792 FP/image.

Relative to ANN at the displayed locked thresholds, T=4 lost 9.86 recall
percentage points, 12.61 R20 points, 15.45 R40 points, 0.0724 AP, 0.0924 AP75,
and 0.0673 AR@100. Pairing at the nominal 0.425 operating points found 171
ANN-only GT, 27 T=4-only GT, 1,034 detected by both, and 229 missed by both.
T=1 and T=2 suffered severe low-rate quantization loss.

Dense MPS simulation provided no computational benefit. Compared with the
7.68 ms ANN head, T=1/T=2/T=4 required 15.95/18.36/22.25 ms per image. Since
the unchanged DINOv3 encoder dominated runtime, end-to-end latency increased
from 445.49 ms to 453.76/456.17/460.06 ms. The run-level peak MPS driver
allocation was 2,480,521,216 bytes (2.31 GiB), not a per-mode memory
measurement; no memory reduction was demonstrated. The shared checkpoint size
was 11,125,289 bytes (10.61 MiB), and conversion added thresholds/state rather
than a separately smaller learned model.

Spike activity is the total spikes divided by all neuron-timestep
opportunities across the six converted sites. It increased from 0.000227 at
T=1 to 0.013915 at T=4. These sparse rates are not energy measurements, and
ordinary PyTorch/MPS still executes dense operations at every timestep.

## Decision

**NO-GO** for this hybrid fixed-timestep ANN2SNN conversion as an efficiency or
detection improvement. T=4 is the only remotely usable conversion, but it is
less accurate, has weaker heavy-occlusion recall, and is slower than ANN. T=1
and T=2 are not viable. Preserve the negative result; do not infer energy
savings without sparse neuromorphic execution and hardware measurements.

## Full-model compatibility

A faithful full DINOv3-to-SNN conversion is not currently defensible:

- DINOv3 contains signed activations, LayerNorm, GELU, residual paths, RoPE,
  softmax attention, and register/class tokens.
- FCOS includes GroupNorm/GELU and requires precise continuous L/T/R/B
  regression.
- Naively replacing these operations with IF neurons would change the
  architecture and invalidate weight-equivalence claims.

V2 is therefore explicitly a **hybrid partial conversion of six MVR ReLUs**.
The analog box path is preserved because low-bit spike-rate quantization can
directly corrupt localization.

## DTSS decision

The existing learned DTSS masks belong to a separately trained Spiking
Transformer. They cannot be transferred to the converted MVR readout without
training new timestep parameters and defining a real early-exit execution
schedule. Applying those masks after conversion would not be matched-weight,
training-free ANN2SNN. DTSS integration is therefore **blocked**, not silently
approximated. It should be revisited only if a trainable conversion stage and
genuinely skipped kernels are approved.

## SFN decision

`One-Timestep is Enough: Achieving High-performance ANN-to-SNN Conversion via
Scale-and-Fire Neurons` proposes temporal-to-spatial equivalence,
multi-threshold neurons, adaptive scaling/firing, and an attention-specific
SFormer. No verified official implementation suitable for this detector was
identified. Replacing only six MVR ReLUs with an ad-hoc multi-threshold
function would not reproduce the paper. SFN T=1 is therefore **future work**,
while ordinary IF T=1 remains a legitimate low-timestep baseline.

Paper: https://arxiv.org/abs/2510.23383

## Prepared files

- Existing converter: `src/forestpersons/dinov3_ann2snn.py`
- V2 evaluator: `scripts/evaluate_dinov3_mvr_ann2snn_v2.py`
- Existing tests: `tests/test_dinov3_ann2snn.py`
- V2 tests: `tests/test_dinov3_ann2snn_v2.py`
- Reference checkpoint:
  `outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`

## Exact execution order

Run from the repository root. These commands were prepared but not executed by
Codex.

### 1. Focused validation

```bash
REPO="/Users/canberk/Documents/LogXY Project"
ROOT="/Users/canberk/Desktop/LogXY"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO"

"$ROOT/.venv-dinov3/bin/python" -m pytest -q \
  tests/test_dinov3_ann2snn.py \
  tests/test_dinov3_ann2snn_v2.py \
  tests/test_dinov3_mvr.py \
  tests/test_detection_evaluation.py
```

Expected: all selected tests pass, including strict MVR checkpoint loading,
T=1/2/4 finite deterministic outputs, output shape, and state-reset checks.

### 2. Calibration200 and locked holdout1200 benchmark

```bash
REPO="/Users/canberk/Documents/LogXY Project"
ROOT="/Users/canberk/Desktop/LogXY"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO"

"$ROOT/.venv-dinov3/bin/python" \
  scripts/evaluate_dinov3_mvr_ann2snn_v2.py \
  --root "$ROOT/data" \
  --checkpoint "$ROOT/outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt" \
  --calibration-manifest "$ROOT/outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json" \
  --holdout-manifest "$ROOT/outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json" \
  --output-dir "$ROOT/outputs/dinov3_mvr/ann2snn_v2_calibration200_holdout1200_t1_2_4_20261026" \
  --device mps \
  --short-side 672 \
  --timesteps 1 2 4 \
  --calibration-percentile 99.9
```

Expected outputs: `summary.json`, `calibration_metrics.csv`,
`holdout_locked_metrics.csv`, `paired_per_gt.csv`, and calibration/holdout
COCO prediction JSON for ANN and T=1/2/4.

## Resource estimate

- No training and no feature-cache regeneration.
- One frozen DINOv3 forward per image pass; calibration200 is read twice,
  followed by holdout1200 once.
- Expected Mac M4 MPS runtime: approximately 15-25 minutes.
- Expected peak MPS driver memory: approximately 2.3-3.0 GiB.
- Expected output storage: below 1 GiB.

## Closure criteria

The ANN2SNN phase can close when:

1. prepared tests pass without state leakage;
2. ANN and T=1/2/4 complete on exactly the same holdout images;
3. thresholds are selected only on calibration200;
4. actual holdout FP/image is reported rather than assumed;
5. accuracy loss, latency, memory, and spike activity are reported separately;
6. no energy claim is made without neuromorphic hardware measurement;
7. negative T=1/T=2 outcomes are retained rather than tuned on holdout.

Because calibration200 and holdout1200 have been examined previously and are
not proven scene-disjoint, a strong positive result would still require a fresh
scene-grouped independent test before a general claim.
