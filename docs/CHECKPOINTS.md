# Checkpoints

Weights are not stored in Git. `configs/checkpoints.json` is the authoritative
machine-readable transfer manifest for the selected RGB/thermal Frozen, LoRA,
YOLO and adaptation references. It records full SHA-256 values, expected
portable filenames, architecture, benchmark and operating threshold.

The external researcher should receive files through an approved encrypted
transfer, place them below `LOGXY_CHECKPOINT_ROOT`, and run:

```bash
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT"
```

Required DINOv3 pretrained backbone access is separate from project detection
heads. Hugging Face authentication/license acceptance may be required by the
upstream model. A hash-valid project checkpoint is still incompatible if its
architecture or preprocessing does not match the manifest/report.

Selected files include RGB Frozen/LoRA Full-MVR, RGB YOLO11s, thermal
Frozen/LoRA Full-MVR, thermal YOLO11s final-epoch `last.pt`, and the POP
adaptation reference. The
manifest path is a transfer convention; original historical artifact paths are
retained in reports for provenance.
