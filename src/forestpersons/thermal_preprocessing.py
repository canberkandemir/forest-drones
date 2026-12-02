"""Deterministic 8-bit thermal-render preprocessing for Phase 16A.11.

These operations act on rendered intensities. They do not recover radiometric
temperature and they never change image geometry.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter
from skimage import exposure, restoration


METHODS = (
    "none",
    "identity",
    "clahe",
    "percentile",
    "gamma",
    "gaussian",
    "bilateral",
    "combined",
)


@dataclass(frozen=True)
class ThermalPreprocessingConfig:
    method: str = "identity"
    percentile_low: float = 1.0
    percentile_high: float = 99.0
    gamma: float = 0.8
    clahe_clip_limit: float = 0.02
    clahe_tiles: int = 8
    gaussian_radius: float = 1.0
    bilateral_sigma_color: float = 0.05
    bilateral_sigma_spatial: float = 1.0

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unsupported thermal preprocessing: {self.method}")
        if not 0 <= self.percentile_low < self.percentile_high <= 100:
            raise ValueError("Percentile bounds must satisfy 0 <= low < high <= 100")
        if self.gamma <= 0 or self.clahe_clip_limit <= 0 or self.clahe_tiles <= 0:
            raise ValueError("Gamma and CLAHE parameters must be positive")
        if self.gaussian_radius < 0 or self.bilateral_sigma_color <= 0:
            raise ValueError("Filter parameters are invalid")
        if self.bilateral_sigma_spatial <= 0:
            raise ValueError("Bilateral spatial sigma must be positive")


def _uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _percentile(array: np.ndarray, config: ThermalPreprocessingConfig) -> np.ndarray:
    low, high = np.percentile(array, (config.percentile_low, config.percentile_high))
    if high <= low:
        return array.copy()
    return _uint8((array.astype(np.float32) - low) * (255.0 / (high - low)))


def _clahe(array: np.ndarray, config: ThermalPreprocessingConfig) -> np.ndarray:
    if int(array.max()) == int(array.min()):
        return array.copy()
    height, width = array.shape
    kernel = (max(2, height // config.clahe_tiles), max(2, width // config.clahe_tiles))
    normalized = array.astype(np.float32) / 255.0
    result = exposure.equalize_adapthist(
        normalized,
        kernel_size=kernel,
        clip_limit=config.clahe_clip_limit,
        nbins=256,
    )
    return _uint8(result * 255.0)


def preprocess_thermal(
    image: Image.Image,
    config: ThermalPreprocessingConfig | None = None,
) -> Image.Image:
    """Return a three-channel thermal render with unchanged width and height."""

    config = config or ThermalPreprocessingConfig()
    array = np.asarray(image.convert("L"), dtype=np.uint8)
    if config.method == "none":
        return image.convert("RGB")
    if config.method == "identity":
        transformed = array
    elif config.method == "clahe":
        transformed = _clahe(array, config)
    elif config.method == "percentile":
        transformed = _percentile(array, config)
    elif config.method == "gamma":
        transformed = _uint8(
            np.power(array.astype(np.float32) / 255.0, config.gamma) * 255.0
        )
    elif config.method == "gaussian":
        transformed = np.asarray(
            Image.fromarray(array, mode="L").filter(
                ImageFilter.GaussianBlur(radius=config.gaussian_radius)
            ),
            dtype=np.uint8,
        )
    elif config.method == "bilateral":
        transformed = _uint8(
            restoration.denoise_bilateral(
                array.astype(np.float32) / 255.0,
                sigma_color=config.bilateral_sigma_color,
                sigma_spatial=config.bilateral_sigma_spatial,
                channel_axis=None,
            ) * 255.0
        )
    elif config.method == "combined":
        transformed = _clahe(_percentile(array, config), config)
    else:  # pragma: no cover - dataclass validation makes this unreachable
        raise AssertionError(config.method)
    return Image.fromarray(transformed, mode="L").convert("RGB")


def add_thermal_preprocessing_arguments(
    parser: argparse.ArgumentParser,
    *,
    default: str = "identity",
) -> None:
    if default not in METHODS:
        raise ValueError(f"Unsupported default thermal preprocessing: {default}")
    parser.add_argument("--thermal-preprocessing", choices=METHODS, default=default)
    parser.add_argument("--thermal-percentile-low", type=float, default=1.0)
    parser.add_argument("--thermal-percentile-high", type=float, default=99.0)
    parser.add_argument("--thermal-gamma", type=float, default=0.8)
    parser.add_argument("--thermal-clahe-clip-limit", type=float, default=0.02)
    parser.add_argument("--thermal-clahe-tiles", type=int, default=8)
    parser.add_argument("--thermal-gaussian-radius", type=float, default=1.0)
    parser.add_argument("--thermal-bilateral-sigma-color", type=float, default=0.05)
    parser.add_argument("--thermal-bilateral-sigma-spatial", type=float, default=1.0)


def config_from_args(args: argparse.Namespace) -> ThermalPreprocessingConfig:
    return ThermalPreprocessingConfig(
        method=args.thermal_preprocessing,
        percentile_low=args.thermal_percentile_low,
        percentile_high=args.thermal_percentile_high,
        gamma=args.thermal_gamma,
        clahe_clip_limit=args.thermal_clahe_clip_limit,
        clahe_tiles=args.thermal_clahe_tiles,
        gaussian_radius=args.thermal_gaussian_radius,
        bilateral_sigma_color=args.thermal_bilateral_sigma_color,
        bilateral_sigma_spatial=args.thermal_bilateral_sigma_spatial,
    )


def config_dict(config: ThermalPreprocessingConfig) -> dict[str, object]:
    return asdict(config)
