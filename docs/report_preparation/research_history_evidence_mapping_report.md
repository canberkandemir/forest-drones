# Stage 10.2 evidence audit

**14 December 2026 · Prepared for researcher review.** Nine main stages are complete. Report writing remains pending. The [technical blueprint](technical_report_blueprint.md) organizes methods and results by question. The [index guide](README.md) explains how to verify every selected comparison.

## Scope and reconstruction

The baseline is `53df93b`. The review used the proposal text, research notes, presentation extracts, 224 historical report Markdown files, the registry, code, configuration, literature, experiment and statistical inventories, Git milestones and the final selection manifests. Text searches, structured joins and targeted reading were used. This does not constitute a line-by-line scientific re-review of every historical file or full reading of every paper. The unchanged workbook contains 116 sheets and 7,539 XML row elements. It was inspected read-only. The canonical sources for numerical values remain the archived benchmark files.

| Internal period | Evidence trail | Boundary |
|---|---|---|
| Early October | E026–045 and the [October repository audit](../audit/repository_audit_2026-10-12.md) | Dataset acquisition, annotation checks, smoke tests, pretrained grids, linear heads, RX and patch scoring precede the initial Git snapshot. |
| October model development | E046–125, [progress](../../PROGRESS.md) | LoRA, transfer, MVR, feature fusion, ANN2SNN, DTSS and localization include preparation, interrupted work and negative controls. |
| November and early December | E126–213 | RGB–thermal access checks, decoder trials, belongings review, protected-split history, adaptation, forecasting and uncertainty. |
| December integration | E025–001 in broadly reverse registry order, then E214–217 | Statistical audit, calibrated projection, fusion, synthetic coverage, swarm, camera perturbation, consolidation and selection. |
| Handover | E218 | Bibliography and provenance work only. |

[History](complete_research_history.csv) covers 215 frozen consolidation records and three subsequent entries. Artifact dates are hints, not execution timestamps. Undated early work has period context. The [Git milestone export](../benchmarks/mr13_consolidation_20261213/mr13_research_timeline.csv) supplements these hints. The 7,133 benchmark rows across 172 source files include repeated conditions, diagnostics and sweeps. Source-file digests match the consolidation manifest. No training, inference, threshold search, protected evaluation, hardware work or new W&B run was needed.

## Objectives and ownership

The [proposal matrix](research_objective_fulfillment.csv) divides the original aims into 25 traceable items. Thirteen received experimental evaluation, seven partial investigation and two feasibility studies. The Weitefeld pilot was unsuccessful, NOMAD acquisition was blocked and the combined Jetson and quantization item is outside active scope. Evaluation means the question was tested under the stated conditions. It does not imply a positive outcome or full external validation.

[Research provenance](supervisor_research_mapping.csv) adds four later recommendations, three project studies, three engineering adaptations and two literature-only directions. These are representative directions, not counts of individual contributions. Category C means project-originated in the available record, without confirmed supervisor attribution. Original email and chat links remain inaccessible. The [negative catalog](negative_results_evidence_mapping.csv) carries all 98 archived rows, some providing context rather than a failed trial. Blank baselines remain unknown. The selective RGB gain, calibration overshoot with decoupled heads, ANN conversion loss and interrupted training require different interpretations.

## Evidence decisions

The [claim ledger](scientific_claims_ledger.csv) contains 12 qualified comparisons, 12 descriptive pilots, one documented interface statement and three explicit exclusions. The [comparison groups](report_comparability_groups.csv) use 49 distinct archived records. Repeated baselines share a result ID. Some entries are single-condition diagnostics. No universal model ranking follows.

| Finding to check | Canonical evidence | Critical qualification |
|---|---|---|
| RGB AP50 of 0.902704 for YOLO11s versus 0.813294 frozen and 0.819878 LoRA | C01–02 | Image-disjoint holdout1200 with previously seen groups. LoRA minus frozen AP50 interval spans zero. |
| Thermal R25 of 0.998333 for both train3000 heads, with FP25 of 0.231667 frozen and 0.365 LoRA | C04 | Validation only. Compare the correct IoU and training count. |
| Decoder pseudo-mask AP75 of 0.793775 versus box-mask 0.397126 | C05 | AP50 moved in the opposite direction. No inference about true pixel supervision. |
| Thermal single-view to consensus to RGB rescue R25 of 0.83516, 0.975 and 0.98827 | C06–07 | Six positive LOSO scenes, 192 repeated annotations. Rescue and consensus both give 0.33333 FP25. No significance claim for rescue. |
| WBF R25 of 0.98827 at 0.4 FP25. Per-view refinement AP50 of 0.908 at 0.46667 FP25 | C08–09 | Refined localization exceeds 0.425 FP/image at the frozen point. Pooled AP and macro operating metrics are distinct. |
| Tiled rescue R25 of 0.6296 versus zero full-frame | C11–12 | Nine simulated references. Thermal-only slicing increased false alarms. |
| Moving hits from 3/18 to 13/18 and ghosts from 21 to zero | C16 | Six paired simulated worlds. Paired R25 difference 0.5556 with exploratory interval 0.2778–0.7778. No real-swarm evidence. |
| Observed IDF1 of 0.7651 Kalman and 0.7617 ByteTrack-inspired | C18 | Two short simulated episodes with different inputs. No isolated tracker ranking. |
| O6 nominal thermal R25 of 1.0 at 1.0 FP/image, falling to zero recall at minus 10% focus depth | C19–20 | Five references and 22 repeated labels. Software perturbation only. |

Use the [metric definitions](../benchmarks/mr13_consolidation_20261213/mr13_metric_definitions.csv) and [formulations](mathematical_formulation_inventory.csv). Preserve equal-score groups for FROC. A calibration target of 0.425 FP/image cannot certify evaluation compliance. Keep empty-scene FP separate. Do not compare macro LOSO, pooled ranking and independent target tests as if interchangeable.

## Readiness

The 349 literature links include 291 historical links and 58 comparison-specific associations across 225 keys. Only ten academic works have documented local PDF inspection. The audit additionally examined the [ViT paper](https://arxiv.org/pdf/2010.11929) selectively and the abstracts for [FCOS](https://arxiv.org/abs/1904.01355), [LoRA](https://arxiv.org/abs/2106.09685) and [ByteTrack](https://arxiv.org/abs/2110.06864). [DINO-MVR](https://arxiv.org/abs/2605.07221) supplies the term Multi-View Readout. LogXY combines backbone layers and feature scales within one image. Physical viewpoints enter separately through projection.

The method index links 48 mathematical items and 15 algorithm plans to relevant chapters. Generic identities and illustrative reductions are labeled. The 43-term dictionary distinguishes source names, model variants and measurement conventions. Final selection retains 30 profiles, 20 routes and 11 checkpoint manifest records. This audit reused checkpoint verification without loading weights.

The local shortlist comprises 51 existing images inspected at thumbnail scale and two new aggregate charts. The [figure inventory](report_figure_inventory.csv) labels sensitive examples and provides context links rather than claiming that a picture proves a numerical finding. The 43 proposed tables and 15 planned charts require final editorial review. No raw image, paper, prediction or workbook was added to Git.

The [26 gaps](missing_evidence_register.csv) preserve 11 prior cases and 15 report-specific issues. In particular, 101 historical W&B entries remain unverified. Missing thresholds, raw curve points and release rights limit individual claims. Unknowns must remain visible. Review of source passages, rights and attribution is still required during writing. The [Stage 10.3 showcase](../showcase/README.md) follows this mapping. The [internal technical report](../../reports/technical/README.md) followed in Stage 10.4. The university report awaits researcher review.
