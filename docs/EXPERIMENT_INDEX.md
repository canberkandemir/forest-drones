# Experiment Reproduction Index

The authoritative comprehensive index is
`docs/experiment_registry/experiments.csv` (186 records at this preparation
baseline). Each row records phase, question/experiment, status, executable
entry point, dependencies, dataset, model/checkpoint, outputs and limitations.
Original reports and machine-readable benchmarks remain under `docs/reports/`
and `docs/benchmarks/`.

## Research families

| Family | Canonical evidence | Typical status |
|---|---|---|
| Dataset preparation and split integrity | Phase 1, 10, 15, 16A.15 reports | completed / access-gated |
| YOLO11 and DINOv3 MVR detectors | final detector benchmark, Phase 1 benchmark JSON | completed |
| Frozen vs LoRA and label efficiency | Frozen/LoRA reports, Phase 13/16A.16 | completed; one clean-B400 LoRA interrupted |
| Localization/head ablations | FCOS, DFL, losses, assignment, DETR, U-Net reports | mostly NO-GO / bounded pilots |
| Thermal detection and preprocessing | ForestPersonsIR Phase 4–8, 16A.2/6/11 | completed; thermal YOLO train3000 interrupted |
| Anomaly detection | RX, patch-kNN, EfficientAD reports | completed or NO-GO as specified |
| Segmentation | ISIC and box-supervised decoder reports | completed with task-specific limitations |
| Fusion/multi-view | ForestPersons, AOS, RGBTDronePerson reports | mixed; geometry blockers preserved |
| Domain adaptation/generalization | Phase 15, 16A.3/5/5.1/10/12/15 | completed diagnostics/pilots |
| Robustness, uncertainty and errors | Phase 16A.12/14/17 | completed |
| ANN2SNN / efficiency | ANN2SNN and Phase 5 reports | partial conversion; no energy claim |
| DINO-WM temporal prediction | Phase 16B report | completed bounded action-free negative result |

Statuses are meaningful: `COMPLETED`, `NO-GO`, `PREPARED`, `INTERRUPTED`,
`BLOCKED`, and `NOT TESTED` are not interchangeable. If an entry lacks an
executable implementation, the registry/report states that fact; no command is
invented here. Use the exact row's entry point and configuration rather than a
similarly named historical script.
