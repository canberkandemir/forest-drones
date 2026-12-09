"""Bounded DINO-WM-inspired temporal feature prediction utilities.

This module intentionally does not implement action-conditioned DINO-WM or
planning.  It provides leakage-safe temporal windows and a small action-free
predictor for verified ordered observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TemporalObservation:
    scene_id: str
    split: str
    frame_id: str
    path: Path
    timestamp: datetime


@dataclass(frozen=True)
class TemporalWindow:
    scene_id: str
    split: str
    history: tuple[TemporalObservation, ...]
    target: TemporalObservation


def build_temporal_windows(
    observations: Sequence[TemporalObservation],
    *,
    context_length: int,
    max_gap_seconds: float,
    non_overlapping: bool = True,
) -> list[TemporalWindow]:
    """Build causal one-step windows without crossing scenes or split labels."""

    if context_length < 1:
        raise ValueError("context_length must be positive")
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive")
    identities = [(row.scene_id, row.frame_id) for row in observations]
    if len(identities) != len(set(identities)):
        raise ValueError("Temporal observations must have unique scene/frame IDs")

    grouped: dict[tuple[str, str], list[TemporalObservation]] = {}
    for row in observations:
        grouped.setdefault((row.split, row.scene_id), []).append(row)

    windows: list[TemporalWindow] = []
    width = context_length + 1
    for (split, scene_id), rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda row: row.timestamp)
        if any(a.timestamp >= b.timestamp for a, b in zip(rows, rows[1:])):
            raise ValueError(f"Scene {scene_id} timestamps are not strictly increasing")
        next_allowed = 0
        for start in range(0, len(rows) - width + 1):
            if non_overlapping and start < next_allowed:
                continue
            selected = rows[start : start + width]
            gaps = [
                (b.timestamp - a.timestamp).total_seconds()
                for a, b in zip(selected, selected[1:])
            ]
            if any(gap <= 0 or gap > max_gap_seconds for gap in gaps):
                continue
            windows.append(
                TemporalWindow(
                    scene_id=scene_id,
                    split=split,
                    history=tuple(selected[:-1]),
                    target=selected[-1],
                )
            )
            if non_overlapping:
                next_allowed = start + width
    return windows


def assert_partition_isolation(windows: Sequence[TemporalWindow]) -> None:
    """Reject scene or frame overlap between train/validation/test windows."""

    scene_splits: dict[str, set[str]] = {}
    frame_splits: dict[tuple[str, str], set[str]] = {}
    for window in windows:
        scene_splits.setdefault(window.scene_id, set()).add(window.split)
        for row in (*window.history, window.target):
            frame_splits.setdefault((row.scene_id, row.frame_id), set()).add(window.split)
    if any(len(splits) > 1 for splits in scene_splits.values()):
        raise ValueError("Scene leakage across temporal partitions")
    if any(len(splits) > 1 for splits in frame_splits.values()):
        raise ValueError("Frame leakage across temporal partitions")


def frame_causal_mask(context_length: int, patches: int, device=None) -> torch.Tensor:
    """Return a block-causal attention mask for flattened frame/patch tokens."""

    if context_length < 1 or patches < 1:
        raise ValueError("context_length and patches must be positive")
    frame = torch.arange(context_length, device=device).repeat_interleave(patches)
    return frame[None, :] > frame[:, None]


class CausalTemporalFeaturePredictor(nn.Module):
    """Small action-free transformer predicting one future spatial feature map."""

    def __init__(
        self,
        feature_dim: int,
        grid_size: tuple[int, int],
        context_length: int = 3,
        model_dim: int = 96,
        heads: int = 4,
        layers: int = 1,
    ) -> None:
        super().__init__()
        if model_dim % heads:
            raise ValueError("model_dim must be divisible by heads")
        self.feature_dim = feature_dim
        self.grid_size = grid_size
        self.context_length = context_length
        patches = grid_size[0] * grid_size[1]
        self.input_projection = nn.Linear(feature_dim, model_dim)
        self.spatial_position = nn.Parameter(torch.zeros(1, 1, patches, model_dim))
        self.temporal_position = nn.Parameter(
            torch.zeros(1, context_length, 1, model_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_projection = nn.Linear(model_dim, feature_dim)
        nn.init.trunc_normal_(self.spatial_position, std=0.02)
        nn.init.trunc_normal_(self.temporal_position, std=0.02)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Predict ``[B,H,W,C]`` from history ``[B,T,H,W,C]``."""

        if history.ndim != 5:
            raise ValueError("history must have shape [B,T,H,W,C]")
        batch, steps, height, width, channels = history.shape
        if (steps, height, width, channels) != (
            self.context_length,
            *self.grid_size,
            self.feature_dim,
        ):
            raise ValueError("history dimensions do not match predictor configuration")
        patches = height * width
        features = history.reshape(batch, steps, patches, channels)
        tokens = self.input_projection(features)
        tokens = tokens + self.spatial_position + self.temporal_position
        tokens = tokens.reshape(batch, steps * patches, -1)
        mask = frame_causal_mask(steps, patches, device=tokens.device)
        encoded = self.transformer(tokens, mask=mask)
        last = encoded[:, -patches:, :]
        predicted = self.output_projection(last).reshape(batch, height, width, channels)
        return F.normalize(predicted.float(), dim=-1)


def feature_prediction_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> Mapping[str, float]:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    prediction = prediction.float()
    target = target.detach().float()
    cosine = F.cosine_similarity(prediction, target, dim=-1)
    return {
        "mse": float(F.mse_loss(prediction, target).item()),
        "cosine_similarity": float(cosine.mean().item()),
        "spatial_cosine_std": float(cosine.std(unbiased=False).item()),
    }


def persistence_prediction(history: torch.Tensor) -> torch.Tensor:
    if history.ndim != 5:
        raise ValueError("history must have shape [B,T,H,W,C]")
    return history[:, -1].detach()


def average_prediction(history: torch.Tensor) -> torch.Tensor:
    if history.ndim != 5:
        raise ValueError("history must have shape [B,T,H,W,C]")
    return F.normalize(history.mean(dim=1).detach().float(), dim=-1)


def cosine_prediction_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if target.requires_grad:
        raise ValueError("Target features must be detached from the frozen encoder")
    return 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
