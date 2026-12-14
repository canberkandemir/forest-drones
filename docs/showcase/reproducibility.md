# Reproduction guide

## Read the evidence offline

Follow [installation](../../README.md#installation) in a clean checkout. Use `python -m pytest -q tests/test_showcase.py` to check metrics, assets, commands and navigation. [Selection records](model_zoo.md) link the JSON profiles. Match each ID to the [reproduction manifest](../benchmarks/final_selection_20261213/final_reproducibility_manifest.csv) for the source path, digest, commit, W&B ID and dependencies.

## Research prerequisites

Obtain authorized [ForestPersons](https://huggingface.co/datasets/etri/ForestPersons), [ForestPersonsIR](https://huggingface.co/datasets/etri/ForestPersonsIR) and [ForestBelongings](https://huggingface.co/datasets/etri/ForestBelongings) access from ETRI. For geometry follow the [dataset layout](../DATASETS.md) for [AOS](https://zenodo.org/records/4024677) with raw views, poses and labels. Keep protected splits excluded. Use a separate external `LOGXY_ROOT` containing data, models and prerequisite outputs. Keep historical artifacts and caches read-only. Work from copies in a disposable checkout because some scripts write fixed benchmark paths.

Use the [checkpoint inventory](../benchmarks/final_selection_20261213/final_checkpoint_manifest.csv) to set RGB_CKPT to Y and THERMAL_CKPT to T under the external root. Provide the authorized DINOv3 backbone and processor locally. Set RGB_IMAGE and IR_IMAGE to permitted image paths. Use a new empty directory NEW_OUTPUT, a unique NEW_RUN per invocation, WANDB_ENTITY and an external LOGXY_EXPERIMENT_TRACKING_ROOT. Authenticate via `wandb login` privately. Require online initialization and native MPS with FP32. Stop if dependencies or tracking are missing.

## Standalone inference

The portable [CLI](../../scripts/infer_logxy.py) takes explicit source-domain thresholds. For YOLO use a separate environment with the core dependencies and Ultralytics 8.4.175. The historical YOLO requirements use a different NumPy pin. Keep the primary MPS environment separate. The thermal T checkpoint uses the frozen_vs_lora_full_mvr schema. The examples describe individual images and cannot recreate evaluation from a single frame.

```bash
python scripts/infer_logxy.py --model yolo11s --modality rgb --checkpoint "$RGB_CKPT" --input "$RGB_IMAGE" --threshold 0.04 --device mps --output "$NEW_OUTPUT/rgb.json" --track-wandb --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY"
python scripts/infer_logxy.py --model mvr --modality thermal --checkpoint "$THERMAL_CKPT" --input "$IR_IMAGE" --threshold 0.58 --device mps --output "$NEW_OUTPUT/thermal.json" --track-wandb --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY"
```

## Archived commands

These are independent research entry points for an authorized replay. They assume prerequisites accumulated over earlier stages. The geometry and RGB rescue profiles share a single invocation. Preserve exact FP32 thermal maps and the scene partitions. Historical rescue cutoffs were not archived individually. A fresh execution cannot certify exact replay. The selective summary alone cannot recover its predictions.

### Historical benchmark from saved predictions

MR24 saved outputs, manifests, MR23 workbook and historical calibration summaries

```bash
PYTHONPATH=src:. python scripts/run_mr24_historical_sar_reevaluation.py --artifact-root "$LOGXY_ROOT" --output-dir "$NEW_OUTPUT" --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY" --wandb-group mr24_historical_sar_reevaluation --wandb-run-name "$NEW_RUN" --tracking-phase mr24_historical_sar_reevaluation --tracking-local-root "$LOGXY_EXPERIMENT_TRACKING_ROOT"
```

### Calibrated geometry and RGB–thermal fusion

MR18B focus table, non-TEST 4024677 poses, cameras, MR25 thermal cache, MR28 registered RGB and integral caches

```bash
PYTHONPATH=src:. python scripts/run_mr28_multiview_multimodal_fusion.py --data-root "$LOGXY_ROOT" --device mps --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY" --wandb-group mr28_multiview_multimodal_fusion --wandb-run-name "$NEW_RUN" --tracking-phase mr28_multiview_multimodal_fusion --tracking-local-root "$LOGXY_EXPERIMENT_TRACKING_ROOT"
```

### Multi-view simulation and tiling

MR22/29 simulator assets and original calibration caches

```bash
PYTHONPATH=src:. python scripts/run_mr29_multiview_multimodal_simulation.py --data-root "$LOGXY_ROOT" --device mps --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY" --wandb-group mr29_multiview_multimodal_simulation --wandb-run-name "$NEW_RUN" --tracking-phase mr29_multiview_multimodal_simulation --tracking-local-root "$LOGXY_EXPERIMENT_TRACKING_ROOT"
```

### Synchronized motion simulation

MR29 simulator calibration, MR30 schedule, tracking and stream caches

```bash
PYTHONPATH=src:. python scripts/run_mr30_aos_drone_swarm_simulation.py --data-root "$LOGXY_ROOT" --device mps --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY" --wandb-group mr30_aos_drone_swarm_simulation --wandb-run-name "$NEW_RUN" --tracking-phase mr30_aos_drone_swarm_simulation --tracking-local-root "$LOGXY_EXPERIMENT_TRACKING_ROOT"
```

## Regenerate the exhibits

Use a separate working copy with Arial installed. [Graphics](graphics.py) reads only versioned tables. [Media](media.py) requires the exact authorized archived panels and macOS Arial fonts. The private command writes two restricted galleries outside Git. Never publish those GIFs. Check every source against the [rights review](ASSET_ATTRIBUTION.md) before publishing regenerated bytes. Encoding and fonts can change digests.

```bash
python -m pip install resvg-py==0.5.0 imageio-ffmpeg==0.8.2
python docs/showcase/graphics.py
python docs/showcase/media.py "$LOGXY_ROOT"
python docs/showcase/media.py "$LOGXY_ROOT" --private-only "$LOGXY_ROOT/outputs/github_showcase_private"
python docs/showcase/inventory.py
```

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
