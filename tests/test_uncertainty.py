from forestpersons.uncertainty import (
    binary_ranking_metrics,
    choose_uncertainty_cutoff,
    disagreement_features,
    label_candidates,
    risk_coverage,
)


def test_disagreement_penalizes_missing_views() -> None:
    canonical = {"box": [0, 0, 10, 10], "score": 0.8}
    stable = [[{"box": [0, 0, 10, 10], "score": 0.8}]]
    missing = [[]]
    assert disagreement_features(canonical, stable)["box_disagreement"] == 0.0
    assert disagreement_features(canonical, missing)["box_disagreement"] == 1.0
    assert disagreement_features(canonical, missing)["view_support"] == 0.0


def test_candidate_labels_keep_duplicates_separate() -> None:
    gt = [{"box": [0, 0, 10, 10]}]
    predictions = [
        {"box": [0, 0, 10, 10], "score": 0.9},
        {"box": [0, 0, 9, 9], "score": 0.8},
        {"box": [20, 20, 30, 30], "score": 0.7},
    ]
    labels = label_candidates(gt, predictions)
    assert labels[0].true_positive
    assert labels[1].duplicate and not labels[1].true_positive
    assert not labels[2].duplicate and not labels[2].true_positive


def test_binary_metrics_are_perfect_for_perfect_ranking() -> None:
    metrics = binary_ranking_metrics([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
    assert metrics["AUROC"] == 1.0
    assert metrics["AUPRC"] == 1.0


def test_risk_coverage_and_calibration_cutoff() -> None:
    curve = risk_coverage([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert curve["points"][1] == {"coverage": 0.5, "risk": 0.0}
    rows = [
        {"uncertainty": 0.1, "true_positive": True},
        {"uncertainty": 0.2, "true_positive": True},
        {"uncertainty": 0.3, "true_positive": False},
    ]
    selected = choose_uncertainty_cutoff(rows, image_count=2, fp_budget=0.0)
    assert selected["true_positives"] == 2
    assert selected["false_positives"] == 0
