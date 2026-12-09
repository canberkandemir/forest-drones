# GitHub and CUDA Reproducibility Preparation — 2026-12-09

## Scope and baseline

The repository was prepared for an external NVIDIA researcher without moving
historical files or changing model/evaluation behavior. Annotated local tag
`pre-cuda-repro-20261209` points to commit `5c54ee8`, before the portability
changes. Generated presentation/chart directories present in the working tree
were left untouched and excluded by `.gitignore`.

## Audit findings

- The authoritative experiment registry contains 186 pre-preparation rows from
  dataset preparation through Phase 16B. Negative, interrupted and blocked work
  is preserved.
- Canonical DINOv3 code is under `src/forestpersons/`; stable flat scripts are
  retained because reports depend on their paths.
- Canonical MVR train/evaluate CLIs accepted only MPS/CPU and silently fell
  back to CPU. They now use one strict device selector supporting `auto`, CPU,
  MPS and indexed CUDA.
- W&B local evidence previously defaulted to a personal absolute path. Its
  portable default is now `outputs/experiment_tracking`; external paths remain
  configurable.
- Forty-one tracked historical Python/config/benchmark files contained original
  `/Users/canberk` provenance paths at audit time. Maintained defaults no longer
  depend on them. They were not mass-rewritten because doing so would alter
  immutable historical configurations/results.
- Existing pinned PyTorch 2.9/torchvision 0.24 represents the verified MPS
  environment. CUDA installation separates PyTorch selection from portable
  dependencies instead of asserting one CUDA wheel.
- All seven SHA-256 values in `configs/checkpoints.json` were cross-checked
  against the preserved local source artifacts. The thermal YOLO reference is
  explicitly the predeclared final-epoch `last.pt`, not `best.pt`.

## Implemented portability surface

- `src/forestpersons/runtime.py`: strict CUDA/MPS/CPU selection, indexed CUDA,
  synchronization, memory reporting, deterministic seeding and precision
  validation. FP32 remains default; no AMP behavior was silently added.
- `src/forestpersons/paths.py`: environment-configurable roots and
  `${ENV_VAR}` JSON expansion.
- `scripts/logxy_validate.py`: environment, config, dataset-manifest and
  checkpoint-hash validation.
- `scripts/infer_logxy.py`: non-overwriting RGB/thermal, single-image/folder
  inference for Full-MVR and YOLO checkpoints.
- Platform-specific requirement entry files, portable configuration examples,
  selected checkpoint manifest, GPU-limited examples and lightweight CPU CI.
- Focused installation, dataset, checkpoint, training, evaluation,
  architecture, GPU, repository-map and troubleshooting documentation.

## Safety and verification boundary

Datasets, weights, feature caches, predictions, outputs, environments, W&B
state, secrets and presentation-build directories are ignored. No tracked file
exceeded 5 MiB. Filename and content-pattern scans found no tracked credential
or key material. Historical reports contain public run URLs/account provenance
but no API keys. Git history was not rewritten.

CPU/MPS-compatible synthetic tests and CLI/import checks are performed locally.
GitHub Actions runs only CPU validation and downloads no model or dataset.
There is no NVIDIA device on the preparation machine; real CUDA forward,
backward, memory, AMP and custom-operator behavior remain pending external
verification. Prepared DEIMv2/MMDetection work retains its original dependency
and operator blockers.

Final local and clean-clone validation each passed Python compilation, portable
configuration/environment checks, nine maintained CLI `--help` checks, and the
complete maintained suite: **670 passed, 3 skipped**. The two warnings are the
preserved PyTorch transformer nested-tensor warning in DINO-WM tests. JSON
configuration parsing, registry CSV shape, checkpoint-manifest structure,
`git diff --check`, secret-pattern scanning and tracked/new-file size gates also
passed.
