# RTMDet-inspired Full-MVR head assessment

Date: 2026-11-04
Status: **COMPLETED ASSESSMENT — SKIP (no non-redundant bounded head pilot)**

## Verdict

No scientifically clean RTMDet head mechanism remains under the stated
constraints. Implementing a nominal RTMDet-inspired head would either repeat a
completed project experiment or transplant a backbone/neck mechanism into the
wrong component. No code, smoke test, training or inference was run.

RTMDet's paper attributes its main gains to large-kernel depthwise blocks in
the **backbone and neck**, plus soft labels in dynamic assignment. Its detection
head shares convolution weights across feature-pyramid scales while retaining
separate normalization per scale. The current project freezes DINOv3 and the
Full-MVR readout, exposes only one stride-16 feature scale, and asks for a head-
only intervention. Therefore the paper's principal architectural variable
cannot be tested faithfully in this pilot.

Reference: Lyu et al., *RTMDet: An Empirical Study of Designing Real-Time
Object Detectors*, <https://arxiv.org/abs/2212.07784>.

## Mechanism overlap

| RTMDet component | Project status | Decision |
|---|---|---|
| 5x5 depthwise context blocks | RTMDet places these in backbone/neck. Full-MVR already contains depthwise 3x3 fine/coarse contextual aggregation. | A new 5x5 head block would be an unfaithful transplant and would not isolate RTMDet's reported mechanism. |
| Multi-scale neck and shared head across scales | The active detector is single-scale stride 16; FPN and stride-8 pilots were completed NO-GO. | Repeating multi-scale processing is excluded; cross-scale head sharing is undefined for one scale. |
| Separate/task-specific classification and regression transformations | Shared-versus-decoupled FCOS and the TOOD-inspired task-specific head were completed NO-GO. | Redundant. |
| Dynamic soft-label assignment | Exact RTMDet SimOTA cost was not implemented, but task-aligned YOLO assignment and central-top4 Full-MVR assignment were already tested; the positive-assignment audit found no dominant correctness defect. | A further prediction-dependent assignment variant is not sufficiently supported and would test assignment, not a lightweight head. |
| GIoU/IoU-family regression | Pure GIoU and CIoU pilots were completed NO-GO. | Redundant. |
| RTMDet augmentation, long schedule, EMA and CSPNeXt capacity balance | Requires changing training recipe/backbone/neck and long training. | Outside the controlled head-only constraints. |

## Scientific rationale

The documented Full-MVR limitation is high-IoU box localization, especially
scale mismatch under occlusion. Larger receptive field is a plausible general
hypothesis, but the existing Full-MVR readout already supplies fine/native/
coarse contextual branches, while FPN, stride-8, resolution scaling, decoupled
towers, TOOD interaction, DFL and RoI refinement have all tested nearby
mechanisms. Adding a zero-initialized 5x5 depthwise residual solely to the head
would not distinguish RTMDet's backbone/neck representation benefit from an
arbitrary extra convolution and would create another weakly motivated pilot.

The exact RTMDet dynamic soft-label assigner is technically MPS-compatible in
principle, but it is a substantial supervision change and not a detection-head
ablation. Given the assignment audit and the failed task-aligned/central
assignment experiments, there is no evidence strong enough to prioritize it.

## Decision

**SKIP.** Preserve the current Frozen Full-MVR FCOS reference. Do not create an
RTMDet-labeled checkpoint or claim a local RTMDet comparison. A future faithful
RTMDet study would require an explicitly authorized backbone/neck comparison
with multi-scale features, 5x5 depthwise blocks, the documented dynamic soft-
label assignment and a matched training schedule; that is a new architecture
study, not this lightweight head pilot.
