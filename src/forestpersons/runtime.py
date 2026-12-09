"""Portable runtime helpers shared by maintained LogXY entry points.

No precision mode is enabled implicitly.  ``auto`` device selection prefers
CUDA, then MPS, then CPU; an explicit unavailable device is an error rather
than a silent fallback.
"""

from __future__ import annotations

import contextlib
import os
import random
from dataclasses import dataclass

import numpy as np
import torch


DEVICE_HELP = "Device: auto, cpu, mps, cuda, or an indexed CUDA device such as cuda:1"
PRECISIONS = ("fp32", "fp16", "bf16")


def select_device(requested: str = "auto") -> torch.device:
    requested = requested.lower().strip()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested {requested}, but CUDA is unavailable")
        index = 0 if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested cuda:{index}, but only {torch.cuda.device_count()} CUDA device(s) exist"
            )
        return torch.device(f"cuda:{index}")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS, but torch.backends.mps.is_available() is false")
    if device.type not in {"cpu", "mps"}:
        raise ValueError(f"Unsupported device {requested!r}; {DEVICE_HELP}")
    return device


def validate_precision(precision: str, device: torch.device) -> None:
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; choose from {PRECISIONS}")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 is enabled only for CUDA; historical MPS FP16 was numerically unstable")
    if precision == "bf16":
        if device.type != "cuda":
            raise ValueError("BF16 is enabled only for CUDA")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("The selected CUDA device does not report BF16 support")


def autocast_context(precision: str, device: torch.device):
    validate_precision(precision, device)
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_memory_bytes(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def dataloader_pin_memory(device: torch.device) -> bool:
    return device.type == "cuda"


@dataclass(frozen=True)
class RuntimeSummary:
    device: str
    precision: str
    torch_version: str
    cuda_version: str | None
    cuda_devices: int
    mps_available: bool


def runtime_summary(device: torch.device, precision: str = "fp32") -> RuntimeSummary:
    validate_precision(precision, device)
    return RuntimeSummary(
        device=str(device),
        precision=precision,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cuda_devices=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        mps_available=bool(torch.backends.mps.is_available()),
    )


def configure_cuda_allocator() -> None:
    """Apply an opt-in allocator setting before CUDA allocation begins."""
    value = os.environ.get("LOGXY_CUDA_ALLOC_CONF")
    if value and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = value
