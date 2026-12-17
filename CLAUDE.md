# Claude Code Repository Instructions (LogXY)

## Handover sequence

Stages 1–9, the [literature audit](docs/literature/bibliography_audit_report.md), [10.2 evidence mapping](docs/report_preparation/research_history_evidence_mapping_report.md) and [10.3 public showcase](docs/showcase/README.md) are complete. Preserve the [asset review](docs/showcase/ASSET_ATTRIBUTION.md) and run `python -m pytest -q tests/test_showcase.py` when changing exhibits. The [Stage 10.4 technical report](reports/technical/README.md) is complete for internal review. Keep the PDF, editable manuscript and local research imagery outside Git. The [Stage 10.5 university report](reports/internship/README.md) is complete for private review. Keep all personal records and assessment files outside Git. No submission is authorized. The [Stage 10.6 executive summary](reports/executive/README.md) is complete for private review. Keep its manuscript and exports local. The [Stage 10.7 scientific and technical report review](reports/review/README.md) is complete. The [Stage 10.8 final research presentation](reports/presentation/README.md) is complete for private review (speaker notes omitted per researcher instruction; keep PDF, PPTX and editable LaTeX archive local). **Stage 10.9** repository cleanup, **Stage 10.10** [W&B and benchmark audit](reports/wandb_delivery/README.md), and **Stage 10.11** [Claude Code skill & research continuation](.claude/skills/logxy-cluster/SKILL.md) (including [`research-continuation.md`](.claude/skills/logxy-cluster/references/research-continuation.md)) are complete. **Stage 10.12** [final handover package](reports/delivery/README.md) is assembled, SHA-256 verified, and **held locally outside Git awaiting explicit delivery/submission authorization** (no external delivery or GitHub release yet). Follow the [ordered 10.1–10.12 handover plan](docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md#handover-sequence) and [permanent report writing standards](docs/planning/REPORT_WRITING_STANDARDS.md). Keep academic papers outside scope. The Interactive Forest SAR Simulator is an optional post-internship extension.


This repository investigates aerial person detection under dense vegetation
across RGB and thermal modalities (LogXY computer vision research).

## Authoritative Instructions

1. **Read and obey [`AGENTS.md`](AGENTS.md) first.** Nothing in this file
   overrides `AGENTS.md`. Do not introduce conflicting rules or duplicate
   policy prose.
2. **Read repository state before acting:** check [`PROGRESS.md`](PROGRESS.md),
   [`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md), and
   [`docs/experiment_registry/experiments.csv`](docs/experiment_registry/experiments.csv)
   to distinguish completed experiments, prepared tooling, and unexecuted work.
3. **Use the repository-native skill** at
   [`.claude/skills/logxy-cluster/SKILL.md`](.claude/skills/logxy-cluster/SKILL.md)
   for autonomous cluster auditing, dataset preparation (historical subsets and
   full official splits), training, inference, evaluation, and CPU/GPU job
   preparation.

## Non-Negotiable Operational Rules

- **Portable paths only:** Never hardcode personal laptop directories. Resolve
  external artifacts via `LOGXY_DATA_ROOT`, `LOGXY_OUTPUT_ROOT`,
  `LOGXY_CHECKPOINT_ROOT`, `LOGXY_FEATURE_CACHE_ROOT`, and
  `LOGXY_EXPERIMENT_TRACKING_ROOT` (see `.env.example` and
  `configs/portable.example.json`).
- **Strict split & protocol integrity:** Preserve official `train`, `val`, and
  `test` splits. Never merge training, calibration, validation, and test
  partitions into a single training set. Never select thresholds on validation
  or test sets. Never treat `ForestBelongings` as verified person-free negative
  training data, and never train on the independent `AIResQ` benchmark.
- **Mandatory online Weights & Biases tracking:** Every actual training,
  research inference, or evaluation run must initialize online W&B tracking
  before execution and abort on failure. Never silently fall back to offline
  mode. Never upload datasets, images, annotations, raw predictions, feature
  caches, model checkpoints, or API keys.
- **No fabricated claims:** Report NVIDIA CUDA execution as verified only after
  it has actually run on NVIDIA hardware. Do not claim PyTorch DDP or
  multi-node distributed training support unless implemented and validated.
- **Scope boundary:** Keep this repository focused on the LogXY computer vision
  detection/segmentation pipeline. Do not introduce unrelated research stacks
  (such as MALA) unless explicitly requested.
- **Incremental Git discipline:** Follow the Incremental Git Workflow in
  `AGENTS.md` (review diffs, run tests, commit coherent milestones in English,
  keep weights/datasets/secrets outside Git, and verify GitHub Actions CI).
