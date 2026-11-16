# Segmentation research modules

This package is independent from the DINOv3 + Full-MVR + FCOS detector.
`OriginalUNet` implements the conventional encoder–decoder architecture.
ForestPersonsIR currently provides boxes but no verified masks, so the first
baseline uses explicitly weak rectangular targets and is evaluated primarily
through derived person detections. Weak-target agreement is not genuine
segmentation accuracy.
