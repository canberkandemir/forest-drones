"""Unit tests for Phase 16C.7 DinoUNetInspired calibration-only inference HPO."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.segmentation.proposals import (
    _components,
    _components_bfs,
    aggregate_component_confidence,
    mask_probabilities_to_detections,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_phase16c7_dino_unet_calibration as p16c7  # noqa: E402


def test_scipy_and_bfs_components_are_identical() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:5, 2:5] = True
    mask[5, 5] = True  # Diagonal 8-connected extension
    mask[12:15, 14:18] = True
    mask[18, 1] = True

    c_fast = sorted([tuple(sorted(map(tuple, c.tolist()))) for c in _components(mask)])
    c_bfs = sorted([tuple(sorted(map(tuple, c.tolist()))) for c in _components_bfs(mask)])
    assert c_fast == c_bfs
    assert len(c_fast) == 3


def test_score_aggregations_mean_p90_max_ordering() -> None:
    prob = np.zeros((16, 16), dtype=np.float32)
    prob[2:6, 2:6] = 0.50
    prob[3, 3] = 0.95
    prob[4, 4] = 0.85

    det_mean = mask_probabilities_to_detections(
        prob, source_size=(32, 32), mask_threshold=0.40, minimum_area=8, score_aggregation="mean"
    )
    det_p90 = mask_probabilities_to_detections(
        prob, source_size=(32, 32), mask_threshold=0.40, minimum_area=8, score_aggregation="p90"
    )
    det_max = mask_probabilities_to_detections(
        prob, source_size=(32, 32), mask_threshold=0.40, minimum_area=8, score_aggregation="max"
    )
    assert len(det_mean) == 1
    assert det_mean[0]["box"] == det_p90[0]["box"] == det_max[0]["box"]
    assert det_mean[0]["confidence"] < det_p90[0]["confidence"] < det_max[0]["confidence"]
    assert det_max[0]["confidence"] == pytest.approx(0.95)
    assert aggregate_component_confidence(np.array([0.4, 0.8, 0.9]), "p90") == pytest.approx(
        float(np.percentile([0.4, 0.8, 0.9], 90.0))
    )


def test_calibration_grid_search_respects_fp_budget_and_tiebreakers() -> None:
    # 2 calibration images, 1 GT box each at [0, 0, 10, 10] in 20x20 image
    # True blob (area=36, score=0.85) + tiny noise blob (area=10, score=0.75) in img 2
    p1 = np.zeros((20, 20), dtype=np.float32)
    p1[0:6, 0:6] = 0.85
    p2 = np.zeros((20, 20), dtype=np.float32)
    p2[0:6, 0:6] = 0.85
    p2[15:17, 15:20] = 0.75  # area=10 false positive

    cal_probs = [
        {"image_id": 1, "source_size": (20, 20), "file_name": "seq/1.png", "prob": p1},
        {"image_id": 2, "source_size": (20, 20), "file_name": "seq/2.png", "prob": p2},
    ]
    cal_gt_map = {
        1: [EvaluationGroundTruth(1, 101, [0.0, 0.0, 6.0, 6.0], visibility_level=100)],
        2: [EvaluationGroundTruth(2, 102, [0.0, 0.0, 6.0, 6.0], visibility_level=40)],
    }

    rows, selected = p16c7.run_calibration_grid_search(
        "synthetic",
        cal_probs,
        [1, 2],
        cal_gt_map,
        mask_thresholds=(0.50, 0.60),
        min_areas=(8, 16),
        score_aggregations=("mean", "max"),
        score_thresholds=(0.50, 0.80),
        fp_budgets=(0.425, 0.30),
    )
    assert len(rows) == 8
    # Both budgets should achieve 1.0 recall and 0.0 FP/img, tie-breaking to larger min_area=16 and mask_thr=0.60
    for b_key in ("0.425", "0.3"):
        sel = selected[b_key]
        assert sel["calibration_recall_iou50"] == pytest.approx(1.0)
        assert sel["calibration_fp_per_image"] == pytest.approx(0.0)
        assert sel["min_area"] == 16
        assert sel["mask_threshold"] == pytest.approx(0.60)


def test_exact_froc_and_delta_analysis() -> None:
    gt_map = {
        1: [EvaluationGroundTruth(1, 11, [0.0, 0.0, 10.0, 10.0], visibility_level=20)],
        2: [EvaluationGroundTruth(2, 12, [0.0, 0.0, 10.0, 10.0], visibility_level=40)],
    }
    base_preds = {
        1: [
            EvaluationPrediction(1, [0.0, 0.0, 10.0, 10.0], 0.90),
            EvaluationPrediction(1, [20.0, 20.0, 25.0, 25.0], 0.65),  # FP
        ],
        2: [
            EvaluationPrediction(2, [1.0, 1.0, 10.0, 10.0], 0.70),  # TP
            EvaluationPrediction(2, [20.0, 20.0, 25.0, 25.0], 0.62),  # FP
        ],
    }
    cand_preds = {
        1: [EvaluationPrediction(1, [0.0, 0.0, 10.0, 10.0], 0.90)],
        2: [],  # lost TP on GT 12
    }
    froc = p16c7.compute_exact_froc(gt_map, base_preds, [1, 2], 0.50, fp_targets=(0.0, 0.5, 1.0))
    assert froc["at_fp_budgets"]["0.0"]["recall"] == pytest.approx(1.0)

    base_eval = {
        "config_id": "base", "arm": "pseudo", "calibration_fp_budget": 0.425,
        "score_threshold": 0.60, "fp_per_image": 1.0, "false_positives": 2,
        "recall": 1.0, "true_positives": 2, "locked_iou75_recall": 1.0,
        "AP": 0.9, "AP50": 1.0, "AP75": 0.9, "AR100": 0.9,
    }
    cand_eval = {
        "config_id": "cand", "arm": "pseudo", "calibration_fp_budget": 0.30,
        "score_threshold": 0.80, "fp_per_image": 0.0, "false_positives": 0,
        "recall": 0.5, "true_positives": 1, "locked_iou75_recall": 0.5,
        "AP": 0.5, "AP50": 0.5, "AP75": 0.5, "AR100": 0.5,
    }
    delta = p16c7.analyze_error_and_localization_delta(base_eval, cand_eval, gt_map, base_preds, cand_preds, [1, 2])
    assert delta["fp_reduction_pct"] == pytest.approx(100.0)
    assert delta["lost_tp_count_iou50"] == 1
    assert delta["lost_tp_by_visibility"] == {"40": 1}
    assert delta["transfers_under_0425"] is True


def test_cli_help_runs_cleanly() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_phase16c7_dino_unet_calibration.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--pseudo-checkpoint" in proc.stdout
    assert "--box-checkpoint" in proc.stdout
    assert "--wandb-mode" in proc.stdout
