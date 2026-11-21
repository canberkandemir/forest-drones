"""Lightweight, identity-free temporal score aggregation for detections.

The functions in this module never propagate or modify box coordinates. They
only re-score a detection using spatially overlapping candidates in adjacent
ordered frames from the same verified sequence segment.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Sequence

import numpy as np

from .detection import box_iou
from .evaluation import EvaluationPrediction


@dataclass(frozen=True)
class OrderedFrame:
    image_id: int
    frame_index: int
    segment_id: int


@dataclass(frozen=True)
class TemporalScoreConfig:
    window_size: int
    association_iou: float
    alpha: float

    def __post_init__(self) -> None:
        if self.window_size not in (2, 3, 5):
            raise ValueError("window_size must be one of 2, 3 or 5")
        if not 0.0 <= self.association_iou <= 1.0:
            raise ValueError("association_iou must be in [0, 1]")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")


def assign_segments(frame_indices: Sequence[int], starts: Sequence[int]) -> list[int]:
    """Assign ordered frame indices to predeclared, strictly increasing segments."""

    if not frame_indices or not starts:
        raise ValueError("Frame indices and segment starts must be non-empty")
    if list(frame_indices) != sorted(frame_indices) or len(set(frame_indices)) != len(frame_indices):
        raise ValueError("Frame indices must be strictly increasing and unique")
    if list(starts) != sorted(starts) or len(set(starts)) != len(starts):
        raise ValueError("Segment starts must be strictly increasing and unique")
    if starts[0] != frame_indices[0]:
        raise ValueError("The first segment must start at the first frame")
    if any(start not in set(frame_indices) for start in starts):
        raise ValueError("Every segment start must identify an available frame")

    segment_ids: list[int] = []
    segment = 0
    next_start_index = 1
    for frame_index in frame_indices:
        while next_start_index < len(starts) and frame_index >= starts[next_start_index]:
            segment += 1
            next_start_index += 1
        segment_ids.append(segment + 1)
    return segment_ids


def validate_ordered_frames(frames: Sequence[OrderedFrame]) -> None:
    if not frames:
        raise ValueError("At least one ordered frame is required")
    image_ids = [frame.image_id for frame in frames]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Image IDs must be unique")
    by_segment: dict[int, list[int]] = {}
    for frame in frames:
        by_segment.setdefault(frame.segment_id, []).append(frame.frame_index)
    for segment_id, indices in by_segment.items():
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError(f"Segment {segment_id} is not strictly ordered")


def _support_score(
    prediction: EvaluationPrediction,
    neighbor_predictions: Iterable[EvaluationPrediction],
    association_iou: float,
) -> float:
    return max(
        (
            neighbor.confidence
            for neighbor in neighbor_predictions
            if box_iou(prediction.box, neighbor.box) >= association_iou
        ),
        default=0.0,
    )


def _support_scores(
    current: Sequence[EvaluationPrediction],
    neighbors: Sequence[EvaluationPrediction],
    association_iou: float,
) -> list[float]:
    """Vectorized equivalent of :func:`_support_score` for one frame pair."""

    if not current or not neighbors:
        return [0.0] * len(current)
    current_boxes = np.asarray([row.box for row in current], dtype=np.float64)
    neighbor_boxes = np.asarray([row.box for row in neighbors], dtype=np.float64)
    top_left = np.maximum(current_boxes[:, None, :2], neighbor_boxes[None, :, :2])
    bottom_right = np.minimum(current_boxes[:, None, 2:], neighbor_boxes[None, :, 2:])
    intersection = np.prod(np.maximum(0.0, bottom_right - top_left), axis=2)
    current_area = np.prod(np.maximum(0.0, current_boxes[:, 2:] - current_boxes[:, :2]), axis=1)
    neighbor_area = np.prod(np.maximum(0.0, neighbor_boxes[:, 2:] - neighbor_boxes[:, :2]), axis=1)
    union = current_area[:, None] + neighbor_area[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    scores = np.asarray([row.confidence for row in neighbors], dtype=np.float64)
    supported = np.where(iou >= association_iou, scores[None, :], 0.0)
    return supported.max(axis=1).tolist()


def _neighbor_positions(position: int, length: int, window_size: int) -> list[int]:
    if window_size == 2:
        return [position - 1] if position > 0 else []
    radius = window_size // 2
    return [
        index
        for index in range(max(0, position - radius), min(length, position + radius + 1))
        if index != position
    ]


def temporal_rescore(
    predictions: Mapping[int, Sequence[EvaluationPrediction]],
    frames: Sequence[OrderedFrame],
    config: TemporalScoreConfig,
) -> dict[int, list[EvaluationPrediction]]:
    """Re-score boxes from adjacent frames without moving or creating boxes.

    Neighbor frames are selected by position inside each verified segment. A
    missing spatial match contributes zero, so unsupported candidates are
    penalized. Segment boundaries never contribute support.
    """

    validate_ordered_frames(frames)
    grouped: dict[int, list[OrderedFrame]] = {}
    for frame in frames:
        grouped.setdefault(frame.segment_id, []).append(frame)

    rescored: dict[int, list[EvaluationPrediction]] = {}
    for segment_frames in grouped.values():
        for position, frame in enumerate(segment_frames):
            neighbor_frames = [
                segment_frames[index]
                for index in _neighbor_positions(position, len(segment_frames), config.window_size)
            ]
            current = predictions.get(frame.image_id, ())
            supports_by_neighbor = [
                _support_scores(
                    current,
                    predictions.get(neighbor.image_id, ()),
                    config.association_iou,
                )
                for neighbor in neighbor_frames
            ]
            output: list[EvaluationPrediction] = []
            for prediction_index, prediction in enumerate(current):
                supports = [row[prediction_index] for row in supports_by_neighbor]
                # A sequence boundary has no temporal evidence and therefore
                # retains the original confidence instead of being penalized.
                mean_support = sum(supports) / len(supports) if supports else prediction.confidence
                confidence = (1.0 - config.alpha) * prediction.confidence + config.alpha * mean_support
                output.append(replace(prediction, confidence=float(confidence)))
            rescored[frame.image_id] = output
    return rescored


def supported_detection_fraction(
    predictions: Mapping[int, Sequence[EvaluationPrediction]],
    frames: Sequence[OrderedFrame],
    *,
    threshold: float,
    window_size: int,
    association_iou: float,
) -> float:
    """Fraction of retained detections with a match in at least one neighbor."""

    validate_ordered_frames(frames)
    grouped: dict[int, list[OrderedFrame]] = {}
    for frame in frames:
        grouped.setdefault(frame.segment_id, []).append(frame)
    retained = supported = 0
    for segment_frames in grouped.values():
        for position, frame in enumerate(segment_frames):
            neighbors = [
                segment_frames[index]
                for index in _neighbor_positions(position, len(segment_frames), window_size)
            ]
            for prediction in predictions.get(frame.image_id, ()):
                if prediction.confidence < threshold:
                    continue
                retained += 1
                if any(
                    _support_score(
                        prediction,
                        predictions.get(neighbor.image_id, ()),
                        association_iou,
                    )
                    >= threshold
                    for neighbor in neighbors
                ):
                    supported += 1
    return supported / retained if retained else 0.0
