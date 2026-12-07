import pytest
import torch

from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    balanced_mvr_branch_dim,
    select_cached_mvr_layers,
)


def test_select_cached_layers_preserves_order_and_final_semantics() -> None:
    intermediate = torch.stack([torch.full((2, 3, 4), value) for value in (3.0, 6.0, 9.0)])
    final = torch.full((2, 3, 4), 12.0)
    selected = select_cached_mvr_layers(intermediate, final, (3, 6, 9), (9, 3, 12))
    assert selected.shape == (3, 2, 3, 4)
    assert selected[:, 0, 0, 0].tolist() == [9.0, 3.0, 12.0]


@pytest.mark.parametrize("count,expected", [(1, 256), (2, 128), (4, 64)])
def test_balanced_branch_dim_controls_aggregate_capacity(count: int, expected: int) -> None:
    assert balanced_mvr_branch_dim(count) == expected


def test_subset_mvr_forward_and_gradient_flow() -> None:
    model = DINOv3MVRFCOSHead(layer_count=2, branch_dim=128, input_dim=384, hidden_dim=16)
    features = torch.randn(2, 4, 5, 384)
    outputs = model(features)
    assert [tuple(output.shape) for output in outputs] == [(4, 5), (4, 5, 4), (4, 5)]
    sum(output.square().mean() for output in outputs).backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_capacity_matched_layer_arms_have_equal_parameter_counts() -> None:
    counts = []
    for layer_count in (1, 2, 4):
        model = DINOv3MVRFCOSHead(
            layer_count=layer_count,
            branch_dim=balanced_mvr_branch_dim(layer_count),
        )
        counts.append(sum(parameter.numel() for parameter in model.parameters()))
    assert counts == [counts[0]] * len(counts)


def test_layer_selection_rejects_missing_or_duplicate_layers() -> None:
    intermediate = torch.zeros(3, 2, 2, 4)
    final = torch.zeros(2, 2, 4)
    with pytest.raises(ValueError, match="unavailable"):
        select_cached_mvr_layers(intermediate, final, (3, 6, 9), (4,))
    with pytest.raises(ValueError, match="unique"):
        select_cached_mvr_layers(intermediate, final, (3, 6, 9), (3, 3))
