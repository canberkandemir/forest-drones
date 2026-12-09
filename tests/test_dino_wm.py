from datetime import datetime, timedelta
from pathlib import Path

import pytest
import torch

from forestpersons.dino_wm import (
    CausalTemporalFeaturePredictor,
    TemporalObservation,
    assert_partition_isolation,
    average_prediction,
    build_temporal_windows,
    cosine_prediction_loss,
    feature_prediction_metrics,
    frame_causal_mask,
    persistence_prediction,
)


def _observations(scene="A", split="train", count=8, missing_at=None):
    start = datetime(2026, 1, 1)
    rows = []
    offset = 0
    for index in range(count):
        if missing_at == index:
            offset += 10
        stamp = start + timedelta(seconds=index + offset)
        rows.append(TemporalObservation(scene, split, str(index), Path(f"{index}.png"), stamp))
    return rows


def test_window_construction_is_causal_and_rejects_gaps():
    windows = build_temporal_windows(
        _observations(missing_at=4), context_length=3, max_gap_seconds=2
    )
    assert windows
    assert all(window.target.timestamp > window.history[-1].timestamp for window in windows)
    assert all(
        (b.timestamp - a.timestamp).total_seconds() <= 2
        for window in windows
        for a, b in zip((*window.history, window.target), (*window.history, window.target)[1:])
    )


def test_partition_isolation_rejects_scene_overlap():
    train = build_temporal_windows(_observations(split="train"), context_length=2, max_gap_seconds=2)[0]
    test = build_temporal_windows(_observations(split="test"), context_length=2, max_gap_seconds=2)[0]
    with pytest.raises(ValueError, match="Scene leakage"):
        assert_partition_isolation([train, test])


def test_frame_causal_mask_blocks_future_frames_only():
    mask = frame_causal_mask(3, 2)
    assert mask.shape == (6, 6)
    assert not mask[0, 1]
    assert mask[0, 2]
    assert not mask[4, 0]


def test_predictor_shapes_gradients_and_frozen_target():
    model = CausalTemporalFeaturePredictor(8, (2, 3), context_length=3, model_dim=16, heads=4)
    history = torch.randn(2, 3, 2, 3, 8)
    target = torch.randn(2, 2, 3, 8).detach()
    prediction = model(history)
    assert prediction.shape == target.shape
    loss = cosine_prediction_loss(prediction, target)
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    with pytest.raises(ValueError, match="detached"):
        cosine_prediction_loss(prediction, target.requires_grad_())


def test_baselines_and_metrics_support_different_spatial_sizes():
    for height, width in ((2, 3), (4, 5)):
        history = torch.randn(1, 3, height, width, 8)
        target = torch.randn(1, height, width, 8)
        persistence = persistence_prediction(history)
        average = average_prediction(history)
        assert persistence.shape == average.shape == target.shape
        metrics = feature_prediction_metrics(average, target)
        assert set(metrics) == {"mse", "cosine_similarity", "spatial_cosine_std"}


def test_action_metadata_is_not_part_of_action_free_interface():
    model = CausalTemporalFeaturePredictor(8, (2, 2))
    with pytest.raises(TypeError):
        model(torch.randn(1, 3, 2, 2, 8), actions=torch.zeros(1, 3, 2))
