import torch

from scripts.run_phase5_fp16_pilot import _validate_predictions, autocast_mps


def test_cpu_context_is_noop_for_unit_tests() -> None:
    tensor = torch.tensor([1.0])
    with autocast_mps(torch.device("cpu")):
        result = tensor + 1
    assert result.dtype == torch.float32


def test_prediction_validation_rejects_nonfinite_and_invalid_boxes() -> None:
    good = [{"box": [0.0, 1.0, 4.0, 5.0], "confidence": 0.5}]
    assert _validate_predictions(good, 10, 10) == {
        "count": 1, "nonempty": True, "finite": True, "valid_boxes_scores": True,
    }
    bad = [{"box": [4.0, 1.0, 2.0, 5.0], "confidence": float("nan")}]
    result = _validate_predictions(bad, 10, 10)
    assert not result["finite"]
    assert not result["valid_boxes_scores"]


def test_prediction_validation_rejects_empty_output() -> None:
    result = _validate_predictions([], 10, 10)
    assert result == {
        "count": 0,
        "nonempty": False,
        "finite": True,
        "valid_boxes_scores": True,
    }
