"""Minimal DETR head over a frozen trained DINOv3 Full-MVR readout."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from .dinov3_detector import DINOv3MVRReadout, PreprocessInfo


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, width, height = boxes.unbind(-1)
    return torch.stack(
        (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), dim=-1
    )


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), dim=-1
    )


def normalized_targets(
    ground_truth: list[dict[str, Any]], info: PreprocessInfo
) -> torch.Tensor:
    """Convert original-image xyxy GT to normalized resized-image cxcywh."""

    boxes = []
    for target in ground_truth:
        x1, y1, x2, y2 = target["box"]
        resized = torch.tensor(
            [x1 * info.scale_x, y1 * info.scale_y, x2 * info.scale_x, y2 * info.scale_y],
            dtype=torch.float32,
        )
        resized[[0, 2]] /= info.resized_width
        resized[[1, 3]] /= info.resized_height
        cxcywh = box_xyxy_to_cxcywh(resized)
        if bool((cxcywh[2:] > 0).all()):
            boxes.append(cxcywh)
    return torch.stack(boxes) if boxes else torch.empty((0, 4), dtype=torch.float32)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) *
             (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) *
             (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(-1)
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / union.clamp(min=1e-7), union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    iou, union = box_iou(boxes1, boxes2)
    top_left = torch.minimum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.maximum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    enclosing = (bottom_right - top_left).clamp(min=0).prod(-1)
    return iou - (enclosing - union) / enclosing.clamp(min=1e-7)


def sine_position_encoding(height: int, width: int, dim: int, device: torch.device) -> torch.Tensor:
    """Return deterministic normalized 2-D sine/cosine positions [H*W, D]."""

    if dim % 4:
        raise ValueError("Position dimension must be divisible by four")
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    y = (y + 0.5) / max(height, 1) * (2 * math.pi)
    x = (x + 0.5) / max(width, 1) * (2 * math.pi)
    scale = torch.arange(dim // 4, device=device, dtype=torch.float32)
    scale = 10000 ** (2 * torch.div(scale, 2, rounding_mode="floor") / (dim // 2))
    px = x[..., None] / scale
    py = y[..., None] / scale
    return torch.cat((px.sin(), px.cos(), py.sin(), py.cos()), dim=-1).reshape(height * width, dim)


class MVRDETRHead(nn.Module):
    """Three-layer, 100-query DETR decoder over a frozen Full-MVR feature grid."""

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 192,
        queries: int = 100,
        decoder_layers: int = 3,
        attention_heads: int = 6,
    ) -> None:
        super().__init__()
        self.readout = DINOv3MVRReadout(input_dim=input_dim)
        self.token_projection = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder_layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(decoder_layers))
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.query_embedding = nn.Embedding(queries, hidden_dim)
        self.classification = nn.Linear(hidden_dim, 2)
        self.box = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def freeze_readout(self) -> None:
        self.readout.eval()
        for parameter in self.readout.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "MVRDETRHead":
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.readout.parameters()):
            self.readout.eval()
        return self

    def forward(self, layer_features: torch.Tensor) -> dict[str, Any]:
        fused = self.readout(layer_features)
        height, width, _ = fused.shape
        memory = self.token_projection(fused.reshape(height * width, -1))
        memory = memory + sine_position_encoding(height, width, memory.shape[-1], memory.device)
        memory = memory.unsqueeze(0)
        hidden = self.query_embedding.weight.unsqueeze(0)
        outputs = []
        for decoder in self.decoder_layers:
            hidden = decoder(hidden, memory)
            normalized = self.decoder_norm(hidden)
            outputs.append(
                {
                    "pred_logits": self.classification(normalized).squeeze(0),
                    "pred_boxes": self.box(normalized).sigmoid().squeeze(0),
                }
            )
        return {
            **outputs[-1],
            "aux_outputs": outputs[:-1],
        }


def load_and_freeze_mvr_readout(model: MVRDETRHead, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != "mvr":
        raise ValueError("Initialization checkpoint is not a trained Full-MVR model")
    state = checkpoint["model_state"]
    readout_state = {key.removeprefix("readout."): value for key, value in state.items() if key.startswith("readout.")}
    if set(readout_state) != set(model.readout.state_dict()):
        raise ValueError("Full-MVR readout state is incomplete or incompatible")
    model.readout.load_state_dict(readout_state, strict=True)
    model.freeze_readout()
    return checkpoint


class HungarianMatcher:
    def __init__(self, class_cost: float = 1.0, l1_cost: float = 5.0, giou_cost: float = 2.0) -> None:
        if class_cost + l1_cost + giou_cost <= 0:
            raise ValueError("At least one matching cost must be positive")
        self.class_cost = class_cost
        self.l1_cost = l1_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def __call__(self, logits: torch.Tensor, boxes: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if targets.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=boxes.device)
            return empty, empty
        person_cost = -logits.softmax(-1)[:, 0, None]
        l1 = torch.cdist(boxes, targets, p=1)
        giou = -generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(targets))
        cost = self.class_cost * person_cost + self.l1_cost * l1 + self.giou_cost * giou
        query_indices, target_indices = linear_sum_assignment(cost.detach().cpu().numpy())
        return (
            torch.as_tensor(query_indices, dtype=torch.long, device=boxes.device),
            torch.as_tensor(target_indices, dtype=torch.long, device=boxes.device),
        )


class DETRLoss(nn.Module):
    def __init__(
        self,
        matcher: HungarianMatcher | None = None,
        no_object_weight: float = 0.1,
        l1_weight: float = 5.0,
        giou_weight: float = 2.0,
        auxiliary_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.matcher = matcher or HungarianMatcher()
        self.register_buffer("class_weights", torch.tensor([1.0, no_object_weight]))
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        self.auxiliary_weight = auxiliary_weight

    def _layer_loss(self, output: dict[str, torch.Tensor], targets: torch.Tensor) -> dict[str, torch.Tensor]:
        logits, boxes = output["pred_logits"], output["pred_boxes"]
        query_indices, target_indices = self.matcher(logits, boxes, targets)
        labels = torch.ones(logits.shape[0], dtype=torch.long, device=logits.device)
        labels[query_indices] = 0
        classification = F.cross_entropy(logits, labels, weight=self.class_weights)
        if query_indices.numel():
            predicted = boxes[query_indices]
            matched = targets[target_indices]
            l1 = F.l1_loss(predicted, matched, reduction="sum") / targets.shape[0]
            giou_matrix = generalized_box_iou(
                box_cxcywh_to_xyxy(predicted), box_cxcywh_to_xyxy(matched)
            )
            giou = (1.0 - giou_matrix.diag()).sum() / targets.shape[0]
        else:
            l1 = boxes.sum() * 0.0
            giou = boxes.sum() * 0.0
        total = classification + self.l1_weight * l1 + self.giou_weight * giou
        return {"total": total, "classification": classification, "l1": l1, "giou": giou, "matches": query_indices.numel()}

    def forward(self, output: dict[str, Any], targets: torch.Tensor) -> dict[str, torch.Tensor]:
        losses = self._layer_loss(output, targets)
        auxiliary_total = output["pred_boxes"].sum() * 0.0
        for auxiliary in output.get("aux_outputs", []):
            auxiliary_total = auxiliary_total + self._layer_loss(auxiliary, targets)["total"]
        losses["auxiliary"] = auxiliary_total
        losses["total"] = losses["total"] + self.auxiliary_weight * auxiliary_total
        return losses


def decode_detr_predictions(
    output: dict[str, Any], info: PreprocessInfo, confidence_threshold: float = 0.0
) -> list[dict[str, Any]]:
    scores = output["pred_logits"].softmax(-1)[:, 0]
    boxes = box_cxcywh_to_xyxy(output["pred_boxes"])
    boxes[:, [0, 2]] *= info.resized_width
    boxes[:, [1, 3]] *= info.resized_height
    boxes[:, [0, 2]] /= info.scale_x
    boxes[:, [1, 3]] /= info.scale_y
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, info.original_width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, info.original_height - 1)
    valid = ((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) &
             (scores >= confidence_threshold))
    predictions = []
    for box, score in zip(boxes[valid].detach().cpu(), scores[valid].detach().cpu()):
        predictions.append({"box": [float(value) for value in box], "confidence": float(score)})
    return predictions
