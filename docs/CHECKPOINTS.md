# Checkpoints

Weights are not stored in Git. `configs/checkpoints.json` is the authoritative
machine-readable transfer manifest for LogXY RGB/thermal Frozen, LoRA, YOLO11s,
mixed-replay adaptation, clean-B400 block-9, and `DinoUNetInspired` checkpoints.
It records full SHA-256 values, portable filenames relative to
`LOGXY_CHECKPOINT_ROOT`, architecture, required backbone ID, benchmark provenance,
and calibration-locked operating thresholds.

## Transfer and SHA-256 verification

Transfer checkpoints separately via an approved encrypted channel, place them
under `LOGXY_CHECKPOINT_ROOT`, and verify every hash before running inference or
evaluation:

```bash
# Verify all 11 core + extended checkpoints
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT"

# Or verify only the 7 core reference checkpoints
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" \
  --tier core
```

## Core vs. extended tiers

- **`tier: "core"` (7 checkpoints):** Original canonical references preserved
  verbatim: `rgb_frozen_full_mvr`, `rgb_lora_full_mvr`, `rgb_yolo11s_train5000`,
  `thermal_frozen_full_mvr_train1000`, `thermal_lora_full_mvr_train3000`,
  `thermal_yolo11s_train1000`, and `thermal_pop_adapted_full_mvr`. Note that
  `thermal_lora_full_mvr_train3000` has verified provenance from `train3000`
  (historical scripts once carried a misleading `train1000` alias).
- **`tier: "extended"` (4 checkpoints):**
  - `thermal_mixed_replay_1to1`: Frozen Full-MVR adapted with 1:1 POP `train100`
    + ForestPersonsIR `source100` replay (`0.52` POP threshold / `0.61` source
    threshold); also used in Phase 16C.5 thermal SAHI 2×2 tiled inference.
  - `thermal_dino_unet_box_mask`: Phase 16C.6 `DinoUNetInspired` box-mask
    control checkpoint (`256×320`, ForestPersonsIR `train400`, `val600` AP
    `0.4610` / AP75 `0.3449`).
  - `thermal_dino_unet_pseudo_mask`: Phase 16C.6 `DinoUNetInspired`
    box-constrained Otsu thermal pseudo-mask checkpoint (`256×320`, `train400`,
    `test1376` untouched). Initial Phase 16C.6 uncalibrated settings reached
    `val600` AP `0.6809` / AP75 `0.8119` / FROC IoU75@0.425 `0.8667` with high
    false positives (`2.7700` FP/image). Phase 16C.7 calibration-only
    hyperparameter optimization reduced `val600` FP50 to `0.3067` (`95.50%`
    R50, `92.37%` AP50, `79.38%` AP75), and MR-25/MR-28 later established this
    checkpoint as the primary thermal component in real AOS geometric consensus
    (`99.48%` pooled FROC25@0.425, `97.50%` 6-fold LOSO R25, `0.333` FP25,
    `0.000` empty-forest FP).
  - `rgb_clean_b400_block9`: Phase 16C.3 capacity-matched standalone block-9
    FCOS reference on `clean_train400`.
- **`interrupted_resume_candidates` (1 non-final checkpoint):**
  - `rgb_clean_b400_lora_epoch6_interrupted` (`4787ce972834d215166976bac0c05b6d0186cc4f8abe3cbf55c0473cf4b69f46`):
    interrupted epoch 6/20 resume candidate suitable for completion on an external
    CUDA GPU (preferably ≥24 GB VRAM) after verifying optimizer, manifest, and
    config digests.

## Final Selection & Model Zoo

For final-selection mappings from the 11 verified external checkpoints (including
`selective_b_fcos`, `train3000_frozen`, and `train1000_lora`) to the 30 selected,
conditional, and diagnostic pipeline profiles, see the
[Model zoo](showcase/model_zoo.md) and
[final_checkpoint_manifest.csv](benchmarks/final_selection_20261213/final_checkpoint_manifest.csv).

## Upstream backbone requirement

Required pretrained DINOv3 weights (`facebook/dinov3-vits16-pretrain-lvd1689m`)
are separate from project detection heads and decoder weights. Hugging Face
authentication and license acceptance may be required upstream. A hash-valid
project checkpoint is still incompatible if its architecture, modality
preprocessing, or resolution does not match its manifest entry.
