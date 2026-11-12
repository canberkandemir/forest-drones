"""Lightweight TOOD-inspired head over frozen Full-MVR feature maps.

This is intentionally not a full TOOD reproduction.  It keeps the canonical
FCOS losses/assignment/decoder and implements only the MPS-safe T-Head ideas
that were not already covered by earlier project ablations: shared interactive
features, image-conditioned task-specific layer mixing, and a zero-initialized
localization-conditioned classification residual.  Deformable alignment and
Task Alignment Learning assignment are deliberately omitted.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from forestpersons.dinov3_detector import DINOv3FCOSHead


class DynamicTaskMixer(nn.Module):
    """Mix earlier shared stages into the final stage with dynamic residuals.

    Zero initialization makes the initial result exactly ``stages[-1]`` while
    still allowing gradients to reach both context coefficients immediately.
    """

    def __init__(self, channels: int, stage_count: int = 3) -> None:
        super().__init__()
        if stage_count < 2:
            raise ValueError("stage_count must be at least two")
        self.stage_count = stage_count
        self.coefficients = nn.Linear(channels, stage_count - 1)
        nn.init.zeros_(self.coefficients.weight)
        nn.init.zeros_(self.coefficients.bias)

    def forward(self, stages: list[torch.Tensor]) -> torch.Tensor:
        if len(stages) != self.stage_count:
            raise ValueError(f"Expected {self.stage_count} stages, got {len(stages)}")
        reference = stages[-1]
        context = reference.mean(dim=(-2, -1))
        weights = torch.tanh(self.coefficients(context))
        mixed = reference
        for index, stage in enumerate(stages[:-1]):
            mixed = mixed + weights[:, index, None, None] * (stage - reference)
        return mixed


class LightweightTOODHead(nn.Module):
    """Task-interactive FCOS head initialized exactly from a shared FCOS head."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 160) -> None:
        super().__init__()
        canonical = DINOv3FCOSHead(input_dim=input_dim, hidden_dim=hidden_dim)
        self.proj = canonical.proj
        self.shared = canonical.shared
        self.classification = canonical.classification
        self.box = canonical.box
        self.centerness = canonical.centerness
        self.class_mixer = DynamicTaskMixer(hidden_dim)
        self.regression_mixer = DynamicTaskMixer(hidden_dim)
        self.class_adapter = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        self.regression_adapter = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        self.alignment_residual = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        for module in (self.class_adapter, self.regression_adapter, self.alignment_residual):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    @classmethod
    def from_fcos(cls, source: DINOv3FCOSHead) -> "LightweightTOODHead":
        if source.tower_mode != "shared":
            raise ValueError("TOOD pilot initialization requires the shared FCOS tower")
        model = cls(source.proj.in_channels, source.proj.out_channels)
        model.proj.load_state_dict(copy.deepcopy(source.proj.state_dict()))
        model.shared.load_state_dict(copy.deepcopy(source.shared.state_dict()))
        model.classification.load_state_dict(copy.deepcopy(source.classification.state_dict()))
        model.box.load_state_dict(copy.deepcopy(source.box.state_dict()))
        model.centerness.load_state_dict(copy.deepcopy(source.centerness.state_dict()))
        return model

    def _shared_stages(self, projected: torch.Tensor) -> list[torch.Tensor]:
        first = self.shared[1](self.shared[0](projected))
        second = self.shared[4](self.shared[3](self.shared[2](first)))
        third = self.shared[7](self.shared[6](self.shared[5](second)))
        return [first, second, third]

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if features.ndim != 3:
            raise ValueError("features must have shape [height, width, channels]")
        x = features.permute(2, 0, 1).unsqueeze(0)
        stages = self._shared_stages(self.proj(x))
        class_hidden = self.class_mixer(stages)
        regression_hidden = self.regression_mixer(stages)
        class_hidden = class_hidden + self.class_adapter(class_hidden)
        regression_hidden = regression_hidden + self.regression_adapter(regression_hidden)
        class_logits = self.classification(class_hidden) + self.alignment_residual(
            regression_hidden
        )
        box_raw = self.box(regression_hidden)
        centerness_logits = self.centerness(regression_hidden)
        return (
            class_logits.squeeze(0).squeeze(0),
            box_raw.squeeze(0).permute(1, 2, 0),
            centerness_logits.squeeze(0).squeeze(0),
        )


def tood_parameter_groups(model: LightweightTOODHead) -> dict[str, int]:
    new_prefixes = (
        "class_mixer.", "regression_mixer.", "class_adapter.",
        "regression_adapter.", "alignment_residual.",
    )
    new = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith(new_prefixes)
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    return {"total": total, "tood_specific": new, "reused_fcos": total - new}
