# Datasets

No images, masks, thermal frames, annotations requiring redistribution
permission, or archives are committed. Access and license approval remain the
researcher's responsibility.

| Dataset | Modality / labels | Project use and status |
|---|---|---|
| ForestPersons | UAV RGB; person boxes, pose/visibility | Primary train5000, calibration200, val600, holdout1200 and scene diagnostics; gated access |
| ForestPersonsIR | thermal/grayscale and separate RGB camera images; person boxes, pose/visibility | Thermal train/calibration/validation and locked sequence tests; no verified aligned RGB–IR pairs |
| ForestBelongings | RGB belongings annotations | False-positive analysis; non-commercial/use authorization gates apply |
| POP | thermal person boxes | Cross-dataset/generalization and adaptation partitions; keep acquisition groups isolated |
| SARD | UAV/search RGB boxes | Zero-shot cross-dataset pilot; severe domain shift |
| AOS | RGB/thermal integral renderings and raw flights | Integral benchmark only; raw-view 3D reprojection blocked by missing geometry metadata |
| RGBTDronePerson | paired UAV RGB/thermal boxes | Tiny-object/fusion pilots; pairs are misaligned and evaluation is not verified scene-disjoint |
| ISIC 2016 | RGB dermoscopy masks | Independent genuine-mask segmentation validation; not person detection |
| NOMAD / Weitefeld / WiSARD | historical cross-dataset candidates | See Phase 15/16 reports; availability/annotation limitations vary |

Expected local convention is dataset-specific under `LOGXY_DATA_ROOT`, with
versioned manifests kept separately. Preserve official splits and every named
protected partition. Numeric image IDs may be split-local; use split-qualified
identity plus filename checks.

Validate a manifest without training:

```bash
python scripts/logxy_validate.py dataset \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons" \
  --manifest "$LOGXY_DATA_ROOT/manifests/train5000.json" \
  --disjoint-from "$LOGXY_DATA_ROOT/manifests/holdout1200.json" \
  --open-images
```

Dataset-specific preparation commands and official-source evidence are indexed
in `docs/experiment_registry/experiments.csv` and their reports. This document
does not invent universal download commands.
