from scripts.analyze_mvr_occlusion_confirmation import bootstrap_average_recall_delta, percentile


def test_percentile_and_bootstrap_are_deterministic_with_different_gt_counts():
    assert percentile([0.0, 1.0], 0.5) == 0.5
    rows = {
        1: {
            "all": {"ground_truth": 2, "control_tp_sum": 2, "augmentation_tp_sum": 5},
            "visibility": {"20": {"ground_truth": 2, "control_tp_sum": 2, "augmentation_tp_sum": 5}},
        },
        2: {
            "all": {"ground_truth": 1, "control_tp_sum": 2, "augmentation_tp_sum": 1},
            "visibility": {"20": {"ground_truth": 1, "control_tp_sum": 2, "augmentation_tp_sum": 1}},
        },
    }
    first = bootstrap_average_recall_delta(rows, None, iterations=100, seed=3)
    second = bootstrap_average_recall_delta(rows, None, iterations=100, seed=3)
    assert first == second
    assert first[0] <= first[1]
