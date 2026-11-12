# Required W&B experiment tracking

Date: 2026-11-10
Status: **COMPLETED; online and offline smoke tests verified**

## Workflow

`src/forestpersons/experiment_tracking.py` requires every integrated training
or evaluation entry point to initialize an online or offline W&B run before
model work. Online is the default. `WANDB_MODE=offline` or
`--wandb-mode offline` is the explicit no-network path. There is no disabled
CLI mode and no automatic online-to-offline fallback. Initialization failure
raises a clear error and aborts the experiment.

Logged training fields include losses, learning rates, seed, model/readout
configuration, split/manifest identifiers, sampling exposure, runtime and MPS
memory. Evaluation logs the metrics actually produced by each evaluator,
including AP/AP50/AP75/AR@100 and calibration-locked recall, precision,
R20/R40/R70/R100 and FP/image where available. Validation loss is not
fabricated because the canonical MVR evaluators do not calculate it.

## Configuration and safety

```bash
export WANDB_API_KEY="<personal-key>"
export WANDB_PROJECT="logxy"
export WANDB_ENTITY="<optional-team-or-user>"
```

`wandb login` is also supported and stores credentials outside the repository.
For no-network execution, set `WANDB_MODE=offline`; synchronize later only with
an explicit `wandb sync <offline-run-directory>` command.

- Required modes: `online` or `offline`; default `online`.
- Project defaults to `WANDB_PROJECT` or `logxy`.
- `disable_git=True` and `save_code=False` are enforced.
- LogXY never calls artifact, dataset, image, checkpoint or source upload APIs.
- `wandb>=0.22,<1` and `protobuf>=5,<7` are primary requirements.

## Entry-point coverage

Covered and enforced:

- cached DINOv3 head and Full-MVR training;
- online LoRA FCOS and Frozen/LoRA Full-MVR training;
- canonical detector and MVR sampling evaluation;
- ANN2SNN evaluation;
- LoRA FPN and stride-8 optimizer smoke entry points.

The CUDA/MMDetection workflow is externally blocked and is not an active Mac
experiment. Planned WiSARD, RGBTDronePerson and ForestPersonsIR entries do not
yet have executable training commands; any future command must use this adapter
before its registry status becomes executable.

## Verification

W&B 0.31.0 was installed in the isolated DINOv3 environment with protobuf
6.33.6; `pip check` reports no broken requirements.

- Offline metrics-only smoke completed under
  `$LOGXY_ARTIFACT_ROOT/outputs/wandb/offline_smoke_20261110/`.
- Online metrics-only smoke synced to project `logxy`, run ID `tfb832gu`.
- W&B reported **0 media files and 0 artifact files** for the online run.
- Final focused tracking/path/coverage suite: **6 passed**.
- Covered entry points compile and expose the required W&B flags.

Smoke metrics are explicitly synthetic and are not research results.
