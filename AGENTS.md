# Project Guidelines

## Handover sequence

Stages 1–9, the [literature audit](docs/literature/bibliography_audit_report.md), [10.2 evidence mapping](docs/report_preparation/research_history_evidence_mapping_report.md) and [10.3 public showcase](docs/showcase/README.md) are complete. Preserve the [asset review](docs/showcase/ASSET_ATTRIBUTION.md) and run `python -m pytest -q tests/test_showcase.py` when changing exhibits. The [Stage 10.4 technical report](reports/technical/README.md) is complete for internal review. Keep the PDF, editable manuscript and local research imagery outside Git. The [Stage 10.5 university report](reports/internship/README.md) is complete for private review. Keep all personal records and assessment files outside Git. No submission is authorized. The [Stage 10.6 executive summary](reports/executive/README.md) is complete for private review. Keep its manuscript and exports local. The [Stage 10.7 scientific and technical report review](reports/review/README.md) is complete. The [Stage 10.8 final research presentation](reports/presentation/README.md) is complete for private review (speaker notes omitted per researcher instruction; keep PDF, PPTX and editable LaTeX archive local). **Stage 10.9** repository cleanup, **Stage 10.10** [W&B and benchmark audit](reports/wandb_delivery/README.md), and **Stage 10.11** [Claude Code skill & research continuation](.claude/skills/logxy-cluster/SKILL.md) are complete. **Stage 10.12** [final handover package](reports/delivery/README.md) is assembled, SHA-256 verified, and **held locally outside Git awaiting explicit delivery/submission authorization** (no external delivery or GitHub release yet). Follow the [ordered 10.1–10.12 handover plan](docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md#handover-sequence) and [permanent report writing standards](docs/planning/REPORT_WRITING_STANDARDS.md). Keep academic papers outside scope. The Interactive Forest SAR Simulator is an optional post-internship extension.

## Scope

This repository supports a LogXY research internship on DINOv3-based detection
of partially or heavily occluded people in forest imagery. Work incrementally.

The project now contains multiple pilot experiments beyond Phase 1. Before
adding new experiments or reorganizing files, read:

- `PROGRESS.md`
- `docs/audit/repository_audit_2026-10-12.md`
- `docs/experiment_registry/README.md`
- `docs/experiment_registry/experiments.csv`

Treat the experiment registry as the current path-level map of what has run,
what is prepared, and what remains unexecuted.

## Research Background

- The user has already completed a literature review before implementation.
- Treat DINOv3, DINOv2, DINO-WM, ForestPersons, Weitefeld, and the other papers
  referenced in Dr. Davide Baroli's internship PDF as already studied by the
  user.
- Do not restart theoretical research from scratch unless the user asks for it.
- Do not assume access to the user's personal study notes or the full paper
  contents unless they are provided in the session.
- Use Dr. Davide Baroli's internship PDF as the primary project specification,
  and use the relevant papers as technical references when implementation
  choices require them.
- Current priority is translating the research into working code, experiments,
  and evaluation, especially person-detection recall under different vegetation
  occlusion levels.

## Research Rules

- Do not fabricate images, annotations, metadata, metrics, or results.
- Do not train YOLO, DETR-family models, anomaly detectors, SAM, or DINOv3 unless
  the relevant phase is explicitly requested.
- Preserve official train, validation, and test splits.
- Preserve ForestPersons metadata fields such as visibility, pose, difficulty,
  and any additional fields present in the official annotations.
- Treat gated dataset terms seriously. Do not download the full dataset without
  explicit permission.
- Report blockers plainly, especially authentication, missing files, licensing,
  or unavailable dependencies.

## Coding Rules

- Keep `test_dinov3.py` working unless the user explicitly asks to refactor it.
- Prefer small, readable Python modules over notebook-only workflows.
- Avoid heavy dependencies for dataset loading; parse COCO JSON directly unless
  a later phase clearly needs `pycocotools`.
- Add tests for loader behavior using synthetic fixtures when real data is not
  available.
- Use reproducible commands and document anything that depends on local paths or
  credentials.

## Data Layout

Use this layout for local ForestPersons files after approved access:

```text
data/
  images/
  annotations/
    train.json
    val.json
    test.json
```

Large datasets and model weights should stay out of version control.

## Repository Layout

Keep the project organized as follows:

```text
docs/specs/              Internship specifications from LogXY.
docs/papers/             Research papers and dataset references.
assets/sample_images/    Small scratch/demo images used by exploration scripts.
models/                  Local pretrained weights such as YOLO11 checkpoints.
data/annotations/        Official ForestPersons COCO JSON annotations.
data/images/             Approved local ForestPersons image subsets.
src/forestpersons/       Reusable dataset/loading code.
scripts/                 Reproducible project scripts.
tests/                   Lightweight validation tests.
outputs/                 Generated figures, manifests, and evaluation results.
```

Root-level `test_dinov3.py` and `test_yolo.py` are exploratory scripts. Keep
them working, but put new reusable implementation in `src/` or `scripts/`.

## Experiment Status Discipline

- Clearly label selected-subset results as pilot results, not official
  ForestPersons benchmark scores.
- Distinguish completed runs from prepared, interrupted, smoke-only, or
  feasibility-only work.
- Preserve existing checkpoints, metrics, cached features, and output
  directories unless the user explicitly approves a migration.
- Do not move or delete large experiment artifacts as part of ordinary coding
  work. Prefer adding registry entries or README notes first.
- For published baselines, do not claim reproduction unless the architecture,
  weights, environment, and evaluation protocol match the documented setup.

## Incremental Git Workflow

Apply this policy to every remaining research, development, optimization,
deployment, documentation, and repository-maintenance task.

- Commit meaningful, independently validated changes incrementally. Do not wait
  for an entire research phase to finish when an implementation, test set,
  configuration, verified result, report, or bug fix is already a coherent and
  stable milestone.
- Separate implementation, tests, configurations, verified experimental
  results, documentation, and bug fixes into logical commits whenever that
  improves reviewability or allows each milestone to be validated on its own.
- Use clear, descriptive English commit messages that state the purpose of the
  change. Never create empty, artificial, checkpoint-only, or misleading
  commits merely to show activity.
- Before every commit, review the complete staged diff, run the relevant tests
  and consistency checks, scan for credentials and excluded/generated
  artifacts, and confirm that the repository remains stable. Do not commit
  datasets, model weights, secrets, personal credentials, or other ignored
  research artifacts.
- After each meaningful validated milestone, commit the change and push it to
  `origin/main` when doing so is safe. Verify the resulting GitHub Actions run
  and fix failures before continuing dependent work.
- Update `PROGRESS.md` and `docs/experiment_registry/experiments.csv` in the
  same milestone, or in a directly associated documentation commit, whenever
  the change alters experiment status, verified results, reproducibility, or
  the project roadmap. Do not add registry results before they are verified.
- Use a separate working branch when an implementation is incomplete,
  unvalidated, disruptive, or unsafe for `main`. Merge or otherwise land it on
  `main` only after review and validation.
- Never force-push shared branches, knowingly break `main`, overwrite
  historical experiment artifacts, or rewrite published research history.
- If a task explicitly prohibits commits, pushes, or GitHub operations, that
  task-specific restriction takes precedence. Preserve the validated changes
  locally and commit them only after authorization is restored.
