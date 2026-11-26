# Phase 16A.4 — Training-Time Hard Negative Mining

## Outcome

**BLOCKED — unsupported negative labels.** No detector training, mining
inference, calibration, protected evaluation, or W&B run was started. This is
an evidence gate, not a GO/NO-GO model result.

The Phase 10D acquisition-isolated ForestBelongings training partition has 325
images from two acquisition groups and a 120-case review package, but its
review file contains zero human decisions. Therefore it contains **zero
independently verified negative regions**, below the predeclared minimum of
100. The 60 confirmed Phase 10C false positives remain protected evaluation
evidence and are explicitly ineligible for training or calibration.

## Preserved evidence and partition isolation

- Canonical detector: frozen DINOv3 ViT-S/16 + Full-MVR + FCOS.
- Eligible development source: Phase 10D official-train partition only.
- Training groups: `20251130_forest_am_team2_eo_belongings_spot2` and
  `20260714_forest_am_team1_eo_belongings_spot3`.
- Protected source: Phase 10B/10C 1,179-image evaluation partition and all 60
  reviewed cases.
- Sample-key and acquisition-group overlap checks pass between eligible
  training data and protected evaluation data.
- ForestPersons calibration200, val600, holdout1200 and scene216 are unchanged.

Phase 10C labels cannot be moved into development merely because they are
high-quality. That would invalidate the previously frozen evaluation role.

## Saved-prediction mining audit

No new detector inference was needed. The audit reused the canonical Frozen
predictions previously exported for Phase 10D at score threshold 0.59. On the
325 eligible training images, 315 candidates occurred on 195 images:

| Outcome | Count | Supervision status |
|---|---:|---|
| Person TP | 5 | Excluded from negative supervision |
| Belonging overlap requiring review | 198 | Uncertain, not a verified negative |
| Ambiguous or other | 112 | Uncertain, excluded |
| Independently verified negative | 0 | Eligible, but none available |

The 198 overlap candidates comprise clothes 134, bag 22, shoes 21, hat 16 and
gloves 5. Candidate confidence spans 0.5901–0.8763 (median 0.6949). This is a
useful category distribution, but annotation overlap is not proof that a
detection is a false person. Likewise, an image or region without a released
person box cannot be assumed person-free because annotation completeness is
not established for that purpose.

## Why the controlled experiment was not run

The planned arms were:

1. matched control;
2. random verified negatives;
3. mined verified negatives;
4. optional category-balanced verified negatives.

All four remain unexecuted. Running only the control would spend compute
without enabling the requested comparison. Running the other arms would
require silently converting noisy overlap or unannotated regions into ground
truth background, contradicting the protocol and risking suppression of real,
occluded people. Consequently AP, AP75, AR@100, recall, R20/R40, FP/image,
latency, memory and training cost are **unavailable**, not zero.

The existing FCOS training convention applies classification loss to
background locations while regression and centerness are positive-only. No
detector behavior was changed because no defensible new background targets
could be constructed.

## Historical automatic-label context

Phase 10E remains the closest executed comparison, but it used explicitly
noisy silver overlap labels in a post-processing filter rather than training
the detector. On scene216, baseline/logistic/MLP AP was
0.43604/0.43605/0.43512; recall and FP/image remained 0.88225 and 0.48611.
Protected overlap suppression was only 5.03%/3.14%, and all 10 released-person
TPs were retained. Those results neither verify the overlaps as false
positives nor justify detector hard-negative supervision.

## Reproducibility

- Configuration: `configs/phase16a4_hard_negative_mining_20261126.json`
- Benchmark: `docs/benchmarks/phase16a4_hard_negative_mining_20261126.json`
- Local audit: `outputs/forestbelongings/phase16a4_hard_negative_mining_20261126/eligibility_audit.json`
- Audit command:

```bash
PYTHONPATH=.:src python scripts/audit_phase16a4_hard_negatives.py \
  --development-manifest docs/benchmarks/phase10d_forestbelongings_development_20261119/all_development.jsonl \
  --training-cases /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10d_development_20261119/review_packages/training/cases.json \
  --training-reviews /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10d_development_20261119/review_packages/training/reviews.json \
  --protected-cases /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10c_manual_review_20261119/review_v3/cases.json \
  --protected-reviews /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10c_manual_review_20261119/review_v3/reviews.json \
  --frozen-attributions /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10d_development_20261119/frozen_evaluation/attributions.csv \
  --output /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase16a4_hard_negative_mining_20261126/eligibility_audit.json
```

W&B online remains mandatory if future mining inference, training or evaluation
starts. This read-only saved-artifact audit generated no W&B run and uploaded
nothing.

Focused Phase 16A.4/ForestBelongings validation passed 15 tests. The maintained
repository suite passed 547 tests with 3 skips. Python compilation, JSON/CSV
parsing, registry column-width validation and `git diff --check` also passed.

## Remaining requirement

At least 100 independently verified negative regions from the eligible Phase
10D training partition are required to reopen the experiment. The current task
forbids additional manual annotation, so this requirement remains external to
Phase 16A.4. Existing Phase 16A.3 NOMAD acquisition remains separately blocked
by the official download quota.
