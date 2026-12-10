"""Unit tests for Phase 16C.3 capacity-matched DINOv3 block-9 + block-12 fusion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    balanced_mvr_branch_dim,
    select_cached_mvr_layers,
)
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from scripts.evaluate_phase16c3_block9_12 import (
    compute_paired_folder_bootstrap,
    compute_paired_overlap,
    validate_checkpoint_parity,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_blocks9_12_capacity_matches_block9_and_full_mvr() -> None:
    arms = {"block9": (9,), "blocks9_12": (9, 12), "full_mvr": (3, 6, 9, 12)}
    counts = {}
    for name, layers in arms.items():
        branch_dim = balanced_mvr_branch_dim(len(layers), aggregate_channels=256)
        model = DINOv3MVRFCOSHead(layer_count=len(layers), branch_dim=branch_dim)
        counts[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert counts["block9"] == counts["blocks9_12"] == counts["full_mvr"] == 923622
    assert balanced_mvr_branch_dim(2, 256) == 128


def test_blocks9_12_selects_block9_and_final_block12_with_zero_residual_init() -> None:
    intermediate = torch.stack(
        [
            torch.full((3, 4, 384), 3.0),
            torch.full((3, 4, 384), 6.0),
            torch.full((3, 4, 384), 9.0),
        ]
    )
    final = F.normalize(torch.randn(3, 4, 384), dim=-1)
    selected = select_cached_mvr_layers(intermediate, final, (3, 6, 9), (9, 12))
    assert selected.shape == (2, 3, 4, 384)
    assert torch.allclose(selected[0], intermediate[2])
    assert torch.allclose(selected[1], final)

    model = DINOv3MVRFCOSHead(layer_count=2, branch_dim=128)
    fused = model.readout(selected)
    # Zero-initialized residual matches normalized final block 12 at step 0.
    assert torch.allclose(fused, F.normalize(final, dim=-1), atol=1e-5)


def test_validate_checkpoint_parity_accepts_matched_and_rejects_mismatched() -> None:
    base = {
        "fcos_initial_sha256": "abc123",
        "manifest_sha256": "def456",
        "parameter_counts": {"trainable": 923622},
        "completed_epoch": 20,
    }
    summary = validate_checkpoint_parity([("block9", dict(base)), ("blocks9_12", dict(base))])
    assert summary["trainable_parameters"] == 923622
    assert summary["completed_epoch"] == 20

    bad_fcos = dict(base, fcos_initial_sha256="different")
    with pytest.raises(ValueError, match="fcos_initial_sha256"):
        validate_checkpoint_parity([("block9", base), ("blocks9_12", bad_fcos)])

    bad_params = dict(base, parameter_counts={"trainable": 999999})
    with pytest.raises(ValueError, match="capacity-matched"):
        validate_checkpoint_parity([("block9", base), ("blocks9_12", bad_params)])


def test_paired_overlap_and_folder_bootstrap_are_deterministic() -> None:
    overlap = compute_paired_overlap(
        {
            "block9": {(1, 10), (2, 20)},
            "blocks9_12": {(1, 10), (3, 30), (4, 40)},
        },
        [("blocks9_12", "block9")],
    )
    assert overlap[0]["both"] == 1
    assert overlap[0]["arm_a_only"] == 2
    assert overlap[0]["arm_b_only"] == 1
    assert overlap[0]["net_gain_a_minus_b"] == 1

    samples = [
        SimpleNamespace(image_id=1, file_name="seqA/img1.jpg"),
        SimpleNamespace(image_id=2, file_name="seqB/img2.jpg"),
    ]
    gt_map = {
        1: [EvaluationGroundTruth(1, 101, [10.0, 10.0, 50.0, 50.0], 20)],
        2: [EvaluationGroundTruth(2, 102, [20.0, 20.0, 60.0, 60.0], 40)],
    }
    preds = {
        "block9": {
            1: [EvaluationPrediction(1, [10.0, 10.0, 50.0, 50.0], 0.9)],
            2: [],
        },
        "blocks9_12": {
            1: [EvaluationPrediction(1, [10.0, 10.0, 50.0, 50.0], 0.9)],
            2: [EvaluationPrediction(2, [20.0, 20.0, 60.0, 60.0], 0.85)],
        },
    }
    boot1 = compute_paired_folder_bootstrap(
        samples, gt_map, preds, {"block9": 0.5, "blocks9_12": 0.5}, [("blocks9_12", "block9")], 50, 123
    )
    boot2 = compute_paired_folder_bootstrap(
        samples, gt_map, preds, {"block9": 0.5, "blocks9_12": 0.5}, [("blocks9_12", "block9")], 50, 123
    )
    assert boot1 == boot2
    assert boot1["paired_differences"][0]["delta_recall"]["point"] == pytest.approx(0.5)


def test_phase16c3_config_is_portable_and_capacity_matched() -> None:
    cfg = json.loads((REPO_ROOT / "configs/phase16c3_block9_12_fusion_2026-12-10.json").read_text())
    assert cfg["phase"] == "16C.3"
    assert cfg["training"]["expected_trainable_parameters"] == 923622
    assert cfg["evaluation"]["holdout1200_touched"] is False
    for arm in cfg["arms"]:
        assert len(arm["layers"]) * arm["branch_dim"] == arm["aggregate_channels"] == 256
    assert "${LOGXY_ARTIFACT_ROOT}" in cfg["training"]["manifest"]
