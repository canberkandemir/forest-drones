# Lightweight deformable FCOS regression feasibility

Date: 2026-11-02
Status: **BLOCKED — native MPS backward unavailable**

## Existing-work audit

No deformable-convolution head has been implemented or trained for DINOv3
Full-MVR FCOS. The repository contains a prepared MMDetection Deformable Faster
R-CNN workflow, but it was never executed and requires the separate CUDA/MMCV
stack. DEIMv2 zero-shot and fine-tuning feasibility work is architecturally
different and does not test a deformable FCOS regression convolution.

The closest completed FCOS experiment is the shared-versus-decoupled tower
pilot. Decoupling added an ordinary independent regression tower and was
NO-GO: AP75 changed from 0.2254 to 0.2356 and IoU>=0.75 coverage from 316 to
319, while the experimental operating point reached 0.490 FP/image.

## Minimum technically controlled design

The historical shared FCOS tower feeds classification, box regression and
centerness. A deformable box-only test must therefore avoid replacing a shared
convolution. The smallest controlled design would be:

1. retain the historical shared tower for classification and centerness;
2. add one regression-only 3x3 refinement convolution before the existing box
   predictor;
3. compare an ordinary 3x3 control against a 3x3 deformable convolution with a
   zero-initialized offset predictor;
4. copy all compatible Full-MVR FCOS weights identically and initialize the
   control/deformable regression modules from matched seeds;
5. preserve Smooth L1, all-cell assignment, scoring, preprocessing and NMS.

This would isolate adaptive sampling without reusing the previously rejected
fully decoupled tower. It remains unimplemented because the required operator
cannot train natively on the target device.

## Verified environment result

Environment:

- Apple M4 / MPS
- PyTorch 2.9.0
- torchvision 0.24.0
- `torchvision.ops.deform_conv2d`

A synthetic CPU forward/backward pass succeeded. The equivalent MPS forward
reached the backward pass, which raised:

```text
NotImplementedError: torchvision::_deform_conv2d_backward is not currently
implemented for the MPS device
```

PyTorch suggests `PYTORCH_ENABLE_MPS_FALLBACK=1`, which would move the
unsupported operation to CPU. That is not a native MPS implementation, adds
device-transfer/runtime uncertainty, and does not satisfy this experiment's
explicit stop condition. The CUDA/MMCV DCNv2/DCNv3 alternatives require custom
compiled CUDA operations and are also outside the approved environment.

## Proposed pilot if native support becomes available

Only after a verified native MPS backward implementation exists:

- train5000 cached Full-MVR features;
- matched ordinary-3x3 and deformable-3x3 arms;
- two epochs, seed 20261012, identical AdamW schedule and initialization;
- calibration200-only threshold selection;
- locked val600 evaluation;
- AP/AP50/AP75, AR@100, recall, R20/R40, actual FP/image and post-NMS
  IoU>=0.75 coverage;
- GO only for AP75 +0.015, IoU>=0.75 coverage +2 percentage points,
  FP/image <=0.425 and no meaningful AP/recall/R20/R40 regression.

Estimated cached-feature training cost would be roughly 15–25 minutes per arm,
but this is not a measured value and CPU fallback could be substantially slower.

## Decision

**BLOCKED / NO RUN.** Do not implement a fallback or launch the pilot on the
current Mac environment. Reassess only if torchvision adds native MPS
`deform_conv2d` backward support or an explicitly approved CUDA environment is
made available.
