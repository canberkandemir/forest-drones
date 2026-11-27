from forestpersons.occlusion_analysis import analyze_operating_predictions, size_group


def test_operating_analysis_counts_size_duplicates_and_background() -> None:
    ground_truth = {1: [{"annotation_id": 10, "box": [0, 0, 20, 20]}]}
    predictions = {1: [
        {"box": [0, 0, 20, 20], "score": 0.9},
        {"box": [0, 0, 20, 20], "score": 0.8},
        {"box": [50, 50, 60, 60], "score": 0.7},
    ]}
    result = analyze_operating_predictions(ground_truth, predictions, {1: "scene"}, 0.5)
    assert result["by_size"]["small"]["recall"] == 1.0
    assert result["duplicate_false_positives"] == 1
    assert result["background_or_localization_false_positives"] == 1
    assert result["by_scene"]["scene"]["false_positives_per_image"] == 2.0
    assert size_group([0, 0, 32, 32]) == "medium"
