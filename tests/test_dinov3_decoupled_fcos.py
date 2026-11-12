from __future__ import annotations

from pathlib import Path

import torch

from forestpersons.dinov3_detector import DINOv3FCOSHead, DINOv3MVRFCOSHead
from scripts.evaluate_mvr_sampling_experiment import localization_diagnostics
from scripts.train_dinov3_mvr_fcos import initialize_from_mvr_checkpoint, make_model


def features() -> torch.Tensor:
    return torch.randn(4, 5, 7, 384)


def test_shared_mode_preserves_legacy_state_and_outputs() -> None:
    torch.manual_seed(3)
    legacy = DINOv3MVRFCOSHead()
    shared = DINOv3MVRFCOSHead(tower_mode="shared")
    shared.load_state_dict(legacy.state_dict(), strict=True)
    assert tuple(shared.state_dict()) == tuple(legacy.state_dict())
    sample = features()
    for expected, actual in zip(legacy(sample), shared(sample)):
        assert torch.equal(actual, expected)


def test_decoupled_clone_matches_shared_at_initialization() -> None:
    torch.manual_seed(5)
    shared = DINOv3FCOSHead()
    decoupled = make_model("baseline", shared.state_dict(), tower_mode="decoupled")
    assert decoupled.regression is not None
    for name, value in shared.shared.state_dict().items():
        assert torch.equal(decoupled.regression.state_dict()[name], value)
    sample = torch.randn(5, 7, 384)
    for expected, actual in zip(shared(sample), decoupled(sample)):
        assert torch.equal(actual, expected)


def test_decoupled_towers_receive_task_specific_gradients() -> None:
    model = DINOv3FCOSHead(tower_mode="decoupled")
    class_logits, boxes, centerness = model(torch.randn(5, 7, 384))
    class_logits.mean().backward(retain_graph=True)
    assert model.shared[2].weight.grad is not None
    assert model.regression[2].weight.grad is None
    model.zero_grad(set_to_none=True)
    (boxes.mean() + centerness.mean()).backward()
    assert model.shared[2].weight.grad is None
    assert model.regression[2].weight.grad is not None
    assert torch.isfinite(model.regression[2].weight.grad).all()


def test_shared_checkpoint_initializes_both_decoupled_towers(tmp_path: Path) -> None:
    source = DINOv3MVRFCOSHead()
    path = tmp_path / "shared.pt"
    torch.save({"arm": "mvr", "model_state": source.state_dict()}, path)
    restored = DINOv3MVRFCOSHead(tower_mode="decoupled")
    initialize_from_mvr_checkpoint(restored, path, "decoupled")
    for name, value in restored.fcos.shared.state_dict().items():
        assert torch.equal(restored.fcos.regression.state_dict()[name], value)
    sample = features()
    for expected, actual in zip(source(sample), restored(sample)):
        assert torch.equal(actual, expected)


def test_localization_diagnostics_handles_different_candidate_counts() -> None:
    from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction

    gt = {
        1: [EvaluationGroundTruth(1, 11, [0.0, 0.0, 10.0, 10.0], 20)],
        2: [EvaluationGroundTruth(2, 22, [0.0, 0.0, 20.0, 20.0], 40)],
    }
    predictions = {
        1: [EvaluationPrediction(1, [0.0, 0.0, 10.0, 10.0], 0.9)],
        2: [
            EvaluationPrediction(2, [0.0, 0.0, 10.0, 10.0], 0.8),
            EvaluationPrediction(2, [30.0, 30.0, 40.0, 40.0], 0.1),
        ],
    }
    result = localization_diagnostics(gt, predictions)
    assert result["ground_truth"] == 2
    assert result["best_candidate_iou_ge_050"] == 1
    assert result["best_candidate_iou_ge_075"] == 1
    assert -1.0 <= result["score_best_gt_iou_spearman"] <= 1.0
