# Frozen DINOv3 Full-MVR DETR-head feasibility

Date: 2026-11-02
Status: **FEASIBILITY COMPLETE — GO FOR IMPLEMENTATION, NOT EXECUTED**

## Workplan alignment

Davide's workplan explicitly asks for published ForestPersons DETR-family
baselines and for light DINOv3 decoders. It does not specifically require a
custom DINOv3-to-DETR hybrid. The proposed experiment is therefore a justified
head-ablation extension: it tests whether query-based set prediction closes the
measured high-IoU localization gap while retaining the existing frozen DINOv3
representation.

## Historical inventory

| Item | Status | Relevant finding |
|---|---|---|
| DETR R50 MMDetection workflow | Prepared only | Colab/CUDA dependency setup did not complete; no checkpoint or metric. |
| Deformable Faster R-CNN/DCN | Prepared only | Requires CUDA/MMCV custom operations; no run. |
| Custom DINOv3 LoRA DETR head | Cancelled before training | Three unfinished files were removed on 2026-10-16; no checkpoint, process or result existed. |
| Official DEIMv2-S zero-shot | Completed | Distilled ViT-Tiny, not the current ViT-S backbone; val600 AP 0.3408, AP75 0.3544, AR@100 0.6016, R20 0.1782 and 0.370 FP/image at an exploratory threshold. |
| DEIMv2-S training smoke | Completed feasibility | Official losses and gradients were finite, but deformable-attention backward requires CPU fallback for `grid_sampler_2d_backward`. |
| DEIMv2-S train400 fine-tuning | Prepared, not run | License/supervisor gate remains; not a matched frozen-DINOv3 head comparison. |
| Published ForestPersons DETR/DINO rows | Literature reference | Not project reproductions; paper DINO is the DETR-family detector, not DINOv3. |

No completed experiment connects the existing cached Hugging Face DINOv3
ViT-S/16 Full-MVR representation to a DETR-family detection head.

## Cache and target feasibility

The existing train5000 intermediate cache is complete. It stores blocks 3/6/9;
the final-layer cache supplies block 12. At short side 672, train grids range
from 42x75 to 42x89, or at most 3,738 memory tokens. Train5000 contains at most
five GT people per image (mean 1.283; 99th percentile 3), so 100 object queries
are more than sufficient.

No new backbone inference or feature cache is required.

## Minimal architecture

Use the existing trained Full-MVR readout to produce a 384-channel native
stride-16 feature grid, then freeze it for both arms. Freezing the readout and
DINOv3 isolates the detection-head change and prevents the experiment from
mixing backbone/readout adaptation with head replacement.

### DETR arm

1. Flatten the `[H,W,384]` Full-MVR grid to memory tokens.
2. Project 384 to `d_model=192` with a learned linear layer.
3. Add deterministic 2D sine/cosine positional encodings derived from patch
   coordinates.
4. Use 100 learned object queries and a three-layer pre-norm
   `nn.TransformerDecoder` with six heads, FFN width 768 and dropout 0.1.
5. Predict two logits per query (`person`, `no-object`) and normalized sigmoid
   `cx,cy,w,h` through a three-layer MLP.
6. Decode with independent image width/height scaling and no NMS, following
   standard DETR set prediction.

The temporary architecture used for compatibility testing has 1,949,190
parameters. The production implementation should expose these values in its
configuration rather than hard-code train5000 paths.

### Matching and losses

Use one-to-one Hungarian matching on detached CPU costs:

- person classification cost: 1;
- normalized L1 box cost: 5;
- GIoU cost: 2.

Training losses use cross-entropy with no-object coefficient 0.1, normalized
L1 box loss weight 5 and GIoU loss weight 2. Apply auxiliary versions of the
same losses to decoder layers 1 and 2. These losses are part of the DETR head,
not a repeat of the prior FCOS GIoU/CIoU regression experiments.

### Matched FCOS control

Freeze the identical trained Full-MVR readout. Deterministically reinitialize
the complete canonical shared FCOS head rather than continuing its trained
weights. This avoids comparing a fresh DETR decoder with an already-trained
FCOS predictor. Both arms use the same train5000 images/order, seed 20261012,
20 epochs, AdamW (`lr=3e-4`, weight decay `1e-4`), batch size 1, no schedule,
and gradient clipping at 5.0. The existing trained Full-MVR FCOS checkpoint is
reported separately as a historical reference, not as the matched control.

Twenty epochs are preferred to a two-epoch pilot because DETR set prediction
converges more slowly and a two-epoch negative result would not be interpretable.

## MPS compatibility

The existing DINOv3 environment contains PyTorch 2.9.0, torchvision 0.24.0 and
SciPy Hungarian assignment. A synthetic maximum-grid test used 3,738 memory
tokens, 100 queries and the proposed three-layer decoder:

- MPS forward/backward and AdamW updates were finite;
- all 67 trainable gradient tensors were nonzero;
- output shapes were `[1,100,2]` and `[1,100,4]`;
- warm synthetic optimizer steps averaged 0.0305 seconds;
- observed MPS driver allocation after the test was about 245 MiB;
- SciPy matched 100 queries to five GT targets successfully.

The design uses standard matrix multiplication, attention and normalization.
It has no deformable attention, `grid_sample`, torchvision deformable
convolution, MMCV or custom CUDA operator.

## Execution gates and estimated cost

Before full training, implementation must pass:

- feature/position shape and patch-grid alignment tests;
- normalized `cxcywh` encode/decode round trips with independent x/y scales;
- Hungarian one-to-one matching, empty-target and multi-person tests;
- finite MPS gradients for every decoder/head group;
- deterministic checkpoint save/load and query-state reset;
- an eight-image overfit/sanity run showing decreasing matched box loss.

Expected cached-feature cost on the M4 16 GB is approximately 2-3 hours for
the fresh FCOS control and 3-5 hours for DETR, or 5-8 hours sequentially. Peak
MPS memory is expected below 2 GiB because the backbone is absent, but these
are estimates until a real-data smoke test is implemented. Saving every epoch
for both arms should remain below about 1.5 GiB.

## Evaluation protocol

Select each arm's operating threshold on calibration200 only, targeting actual
FP/image <=0.425. Evaluate once on identical val600 images with canonical
one-to-one IoU matching and COCO metrics:

- AP, AP50, AP75 and AR@100;
- recall, R20 and R40 at the locked threshold;
- actual FP/image and precision;
- post-query IoU>=0.75 GT coverage;
- paired recovered/lost GT and inference latency.

Do not tune on holdout1200 or scene216. DETR remains NMS-free; do not add NMS
after observing val600.

## Decision criteria

Proceed beyond the controlled run only if DETR achieves all of:

- AP75 improvement >=0.015 over the freshly trained matched FCOS control;
- post-query IoU>=0.75 coverage improvement >=2 percentage points;
- actual FP/image <=0.425 at the calibration-locked threshold;
- AP, overall recall, R20 and R40 no worse by more than 0.01;
- finite stable optimization without persistent destructive clipping.

## Verdict

**GO for isolated implementation and real-data smoke testing.** This is the
smallest technically valid DETR-family head that reuses current DINOv3 caches
and trains natively on MPS. It is not equivalent to official DEIMv2 or the
published DETR baseline, and no performance claim exists until the matched
experiment is executed. No implementation or training was performed in this
audit.
