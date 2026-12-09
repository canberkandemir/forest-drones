# Architecture

The canonical detector is DINOv3 ViT-S/16 plus Full-MVR and a shared FCOS head.
DINOv3 patch tokens from blocks 3, 6, 9 and 12 are projected into native,
fine, and coarse readout paths. The FCOS head predicts person classification,
geometric centerness and log-LTRB distances. Decoding maps grid distances back
to the resized image and then to original coordinates before confidence
filtering and NMS.

Frozen training consumes versioned feature caches. LoRA uses rank-4 q/v
adapters and online image forwarding; frozen caches cannot train adapters.
Thermal inputs are grayscale replicated to three channels and retain the
verified DINOv3 normalization. YOLO11s is a separate reference, not a component
of the architecture.

Canonical implementation: `src/forestpersons/dinov3_detector.py`.
Runtime portability: `src/forestpersons/runtime.py`.
Historical heads, decoders, SNN hybrids and negative variants remain indexed
in `docs/experiment_registry/experiments.csv`.
