# Mandatory Weights & Biases (W&B) Experiment Tracking

Online Weights & Biases tracking is a **permanent, mandatory requirement** for
every actual training, evaluation, and tracked research inference run in LogXY.

## 1. Authorized Configuration (Zero Embedded Credentials)

Configure the external researcher's or team's own W&B account via environment
variables (see `.env.example` — **never** commit `.env`, API keys, or personal
entity names):

```bash
export WANDB_API_KEY="<researcher_wandb_api_key>"   # or run `wandb login`
export WANDB_ENTITY="<authorized_team_or_username>"
export WANDB_PROJECT="logxy"                        # or team project name
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_OUTPUT_ROOT/experiment_tracking"
```

## 2. Hard Operational Rules

1. **Initialize before execution:** `ExperimentTracker.start(...)` runs before
   actual model training, inference, or evaluation begins.
2. **Abort on failure:** If online W&B initialization fails (auth error,
   network/proxy blocked, invalid project/entity), **abort the tracked run**.
3. **Never silently downgrade to offline mode:** Only pass `--wandb-mode offline`
   for synthetic unit tests or explicitly authorized local debugging — never as
   a silent fallback for a real research experiment.
4. **Record all outcomes:** Log completed, failed, and interrupted runs with
   accurate status metadata so historical research evidence stays intact.
5. **Distinguish logging from dashboard verification:** A successful `wandb.finish()`
   confirms data upload; verify actual authenticated W&B dashboard rendering
   (readable native charts, non-empty tables, no NaN/broken panels) whenever
   browser/API inspection is available, and report explicitly whether dashboard
   rendering was verified.

## 3. What MUST Be Logged vs. What MUST NEVER Be Uploaded

### Required Logged Items
- **Configuration:** Architecture, modality, dataset split/manifest SHA-256,
  checkpoint SHA-256, hyperparameters (`epochs`, `batch_size`, `lr`, `seed`,
  `precision`, `image_size`, `fp_budget`), device (`cuda:N` / `mps` / `cpu`).
- **Training dynamics:** Step/epoch losses (`total`, `classification`, `box`,
  `centerness`, `bce`, `dice`), learning rates, gradient norms, runtime, and
  peak GPU/MPS memory bytes.
- **Evaluation metrics:** `AP`, `AP50`, `AP75`, `AR@100`, locked `Recall`,
  `Precision`, `F1`, visibility-stratified `R20/R40/R70/R100`, `FP/image`,
  descriptive `FROC@0.425`, latency (`ms/image`), and native comparison tables
  and bar charts (`tracker.log_table`, `tracker.log_native_bar`).

### Strictly Prohibited Uploads
**NEVER** upload any of the following to W&B:
- Raw dataset images (RGB or thermal) or bounding-box overlay visualizations.
- Ground-truth COCO/YOLO annotation files.
- Raw per-image prediction JSON/SQLite files.
- Trained model checkpoints (`.pt`, `.pth`, `.safetensors`).
- Feature caches (`.pt`, `.npy`).
- API keys, `.env` files, or Hugging Face tokens.

Only aggregate scalar metrics, native W&B tables, and approved programmatically
generated aggregate chart figures may be logged.

## 4. Local Tracking Exports & Cumulative Benchmark Workbook

Every tracked run via `ExperimentTracker` automatically writes local JSON/CSV
records under `$LOGXY_EXPERIMENT_TRACKING_ROOT` (preserving complete offline
auditability alongside W&B).

After completing a validated research milestone:
1. Update `docs/experiment_registry/experiments.csv` and `PROGRESS.md`.
2. Export aggregate evidence tables if publishing a new benchmark slice using
   `scripts/export_wandb_research_evidence.py` and update the cumulative
   benchmark workbook (`scripts/build_wandb_benchmark_workbook.mjs` / phase
   append scripts) without altering historical benchmark entries.
3. Verify W&B dashboards: remove or fix any broken, overlapping, or unreadable
   panels while preserving historical runs.
