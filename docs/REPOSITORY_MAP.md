# Repository Map

Stable paths are preserved because reports and external artifacts cite them.
No bulk relocation was performed.

- `src/forestpersons/`: canonical reusable library (`dinov3_detector.py`,
  `evaluation.py`, `experiment_tracking.py`, `runtime.py`, `paths.py`, SAR
  evaluation, geometric multi-view/multimodal fusion, and 3D AOS simulation).
- `scripts/`: training, evaluation, inference, validation, benchmark
  consolidation, and showcase verification entry points.
- `configs/`: immutable historical protocols, `portable.example.json`,
  `checkpoints.json`, and `configs/final_selection/` (30 pipeline profile
  JSONs).
- `assets/showcase/`: 48 public, attribution-verified exhibits (static figures,
  GIFs, and MP4 demo).
- `docs/showcase/`: model zoo, architecture routing, benchmark results,
  reproducibility guide, asset attribution, and selected references.
- `docs/literature/`: canonical 225-entry BibTeX bibliography and audit record.
- `docs/publication/`: Stage 11 publication roadmap, stage exports (`11.1–11.12I`),
  237-entry publication bibliography, and `docs/publication/final_summary/`
  (sanitized provenance, figure manifest, and validation record for the local
  7-page monochrome LaTeX PDF summary).
- `docs/report_preparation/`: Stage 10.2 frozen evidence mapping and
  report-ready metric tables.
- `docs/reports/`, `docs/benchmarks/`, `docs/experiment_registry/`,
  `docs/planning/`: preserved research reports, CSV/JSON benchmark exports,
  authoritative experiment registry, and master roadmap.
- `reports/`: public handover metadata and audit records for `technical/`,
  `internship/`, `executive/`, `review/`, `presentation/`, `wandb_delivery/`,
  and `delivery/` (private PDFs, PPTX decks, handover ZIPs, and LaTeX source
  archives remain outside Git).
- `.claude/skills/logxy-cluster/`: repository-native Claude Code skill and
  reference documentation.
- `experiments/`: third-party and hardware-specific adapters.
- `tests/`: maintained offline regression suite.

Root exploratory `test_dinov3.py` and `test_yolo.py` are historical smoke
scripts, not maintained pytest entry points.
