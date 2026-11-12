from types import SimpleNamespace

import torch

from scripts.profile_phase5_inference import (
    _prediction_delta,
    _prediction_set_delta,
    _tokens,
    summarize,
)


def test_timing_summary_has_requested_percentiles() -> None:
    result = summarize([0.001, 0.002, 0.003, 0.004])
    assert result["count"] == 4
    assert result["median_ms"] == 2.5
    assert result["p90_ms"] > result["median_ms"]
    assert result["p95_ms"] >= result["p90_ms"]


def test_prediction_delta_detects_exact_and_changed_outputs() -> None:
    reference = [{"box": [1, 2, 3, 4], "confidence": 0.5}]
    assert _prediction_delta(reference, reference)["matches_with_tolerance_1e-4"]
    changed = [{"box": [1, 2, 3.01, 4], "confidence": 0.5}]
    assert not _prediction_delta(changed, reference)["matches_with_tolerance_1e-4"]


def test_prediction_set_delta_ignores_order_only() -> None:
    first = [
        {"box": [0, 0, 2, 2], "confidence": 0.9},
        {"box": [5, 5, 7, 7], "confidence": 0.8},
    ]
    assert _prediction_set_delta(first[::-1], first)["matches_with_tolerance_1e-2"]


def test_token_extraction_preserves_checkpoint_specific_final_semantics() -> None:
    hidden = [torch.zeros((1, 1, 2)) for _ in range(13)]
    hidden[3] = torch.tensor([[[1.0, 0.0]]])
    hidden[6] = torch.tensor([[[0.0, 1.0]]])
    hidden[9] = torch.tensor([[[1.0, 1.0]]])
    hidden[12] = torch.tensor([[[2.0, 1.0]]])
    outputs = SimpleNamespace(
        hidden_states=hidden,
        last_hidden_state=torch.tensor([[[1.0, 2.0]]]),
    )
    info = SimpleNamespace(grid_height=1, grid_width=1)
    hidden12 = _tokens(outputs, info, "hidden12")
    canonical = _tokens(outputs, info, "last_hidden_state")
    assert not torch.equal(hidden12[-1], canonical[-1])
