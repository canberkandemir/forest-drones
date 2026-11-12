# AOS Geometry Feasibility Recheck

Date: 2026-10-31
Status: bounded read-only recheck; no inference, training, download, or model change.

## Verified local inventory

The downloaded Stage 1 AOS data contains 18 scenes, 6,271 raw RGB frames,
6,271 thermal frames, 36 pose JSON files, COLMAP camera/image/point files,
18 KML flight tracks, RGB/FLIR calibration and rectification files, and
9,612 RGB plus 9,612 thermal integral PNGs with paired YOLO labels. Existing
verification records confirm filename-to-pose mapping, equal RGB/thermal pose
counts, and maximum rig-relative-transform deviation below `6e-15`.

## Reprojection verdict: BLOCKED

Available files are sufficient to validate camera-pose conventions and
image-plane ORB/RANSAC overlap, but not the official terrain-aware projection.
The local tree contains no DEM, OBJ, PLY, or equivalent terrain/focal surface.
It also does not contain the exact virtual-camera pose/configuration, focal
surface height/tilt interpretation, source-view order/selection and integral
normalization settings, or original 3D person contours.

The F8 consistency artifact verifies COLMAP world-to-camera `[R|t]`, released
512-pixel intrinsics, and three-view image-plane registration (124 and 156
RANSAC inliers; median reprojection errors 1.37 and 1.09 px). This is not
evidence that people or terrain are correctly aligned. No exact reprojection
test was run because the required geometry is absent.

Required from the AOS authors:

1. Scene terrain/DEM/OBJ/PLY surfaces and their COLMAP-frame transforms.
2. Virtual-camera pose and projection parameters for released integral images.
3. Original 3D person contours or raw-frame annotations with the same frame
   mapping.
4. Exact source-frame ordering and focal-plane/integral normalization settings.

## Integral-image readiness: READY, with scope limits

The official integral representation has scene-disjoint TRAIN/VALID/TEST
folders, exact RGB/thermal stem pairing, byte-identical modality labels, and
validated 512x512 normalized boxes. It supports reproducible evaluation of
integral images, including the existing RGB, thermal and fusion studies. It
does not support raw-view recall or a geometry-aware raw-to-integral comparison
without the missing metadata. Integral results must remain separate from raw
RGB and multiview results.

## SARD decision

SARD mountain200 is already the most useful local above-canopy RGB transfer
study: DINOv3 recall 0.1311 and AR@100 0.1000 versus YOLO recall 0.0787 and
AR@100 0.0482. Existing diagnostics show severe small-target/domain-shift
failure, no visibility labels, and sequence correlation. Tiling was already
negative; further detector adaptation or expansion is not justified before a
dataset with independent scenes and stronger annotation guarantees.

## Single next experiment

After receiving the four metadata items above, run a geometry-only F8
reprojection validation on training scenes. GO requires consistent coordinate
conventions, bounded reprojection error against released integral products,
and a valid raw-frame annotation mapping. NO-GO means retain AOS integral-only
evaluation and do not start raw-view fusion. No new detector training should
precede this test.
