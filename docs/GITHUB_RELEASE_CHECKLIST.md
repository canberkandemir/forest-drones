# GitHub Release Checklist

This repository snapshot was revalidated on 2026-11-12. The configured GitHub
repository is already public. The finalization task explicitly authorized a
verified commit and push to that existing remote; it did not resolve the
remaining project-wide licensing questions below.

## Required Before Public Push

- [ ] Confirm with LogXY and the supervisor whether the repository may be
  public and select a project-wide code license.
- [ ] Review internship reports for company-confidential information.
- [ ] Confirm redistribution permission for the two small sample images.
- [ ] Decide whether to retain the permitted non-commercial DEIMv2 source
  snapshot or replace it with pinned clone instructions.
- [x] Review the staged file list before the finalization commit.
- [x] Confirm that the existing `origin` remote is the intended destination.
- [ ] Decide whether historical `PROGRESS.md` detail is appropriate for a
  public repository or should remain in a supervisor-only branch/archive.

## Automated/Local Checks Completed

- Large datasets, annotations, feature caches, checkpoints, prediction dumps,
  virtual environments, papers, presentations, credentials, logs, profiler
  traces, experiment-tracker state, archives, and common model binaries are
  excluded by `.gitignore`.
- Lightweight subset manifests under `outputs/subsets/` may be published after
  a human confirms that they contain no restricted metadata or local paths.
- The tracked and intended tree contains no checkpoint/archive binary and no
  file larger than 1 MiB. The largest file is an upstream DEIMv2 notebook.
- Secret-pattern scanning found no likely API key, token, or password.
- Personal absolute macOS paths were replaced in public project documentation;
  `/content/drive/...` remains only in the intentional Colab workflow.
- The experiment-registry CSV parses with 142 unique rows; its generated
  benchmark inventory contains the same 142 rows.
- The final publishable candidate is approximately 6 MiB across about 650
  tracked or intended files; all checked Markdown relative links resolve.
- Python source files parse statically. The maintained suite passed with 387
  tests and 3 skips. No training, inference, or model evaluation was run during
  release preparation.
- Only generated Python/pytest caches were removed. Datasets, checkpoints,
  outputs, experiment evidence, and configurations were preserved.

## Suggested First-Commit Review

```bash
git status --short
git add -n .
git diff --check
git diff -- README.md .gitignore docs/GITHUB_RELEASE_CHECKLIST.md
git ls-files -ci --exclude-standard
```

Stage intentionally and inspect `git diff --cached --stat` plus the staged
paths before every commit.

## Preserve Without Publishing

- Local datasets and official gated annotations.
- DINOv3, YOLO, DEIMv2, and experiment checkpoints.
- Cached features, raw predictions, training logs, and generated galleries.
- Virtual environments and Hugging Face credentials/cache.
- Interrupted and legacy outputs referenced by the experiment registry.

No repository files were moved or deleted during this cleanup. Legacy root
entry points (`test_dinov3.py`, `test_yolo.py`) and prepared CUDA/DEIMv2
workflows remain because they are documented historical or reproducibility
artifacts, not demonstrated duplicates.

## Stage 10.9 Final Repository Audit (2026-12-17)

- Repository tracks `1,620` clean files at Stage 10.8 handover with `0`
  ignored-but-tracked files (`git ls-files -ci --exclude-standard`), `0`
  tracked binary deliverables/archives (`.pdf`, `.pptx`, `.zip`, `.pt`, `.pth`,
  `.ckpt`, `.safetensors`, `.DS_Store`), and `0` broken relative Markdown links.
- `docs/experiment_registry/experiments.csv` carries `223` experiment records
  after Stage 10.9 registration (up from `142` in Phase 1).
- Maintained regression suite includes `tests/test_scientific_review.py`
  (`861` passing pytest tests, `3` skips), and `.github/workflows/ci.yml`
  runs `tests/test_scientific_review.py` alongside the portable smoke suite.
- Added `/presentation_output/` to `.gitignore` and removed `21` gitignored
  local `.chart-data-*` scratch directories while preserving all historical
  scripts, configs, reports, `outputs/`, `data/`, and `models/` artifacts.
