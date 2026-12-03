"""Deterministic image corruptions for Phase 16A.12 robustness evaluation.

The transforms model bounded digital degradations. They are not calibrated
physical sensor, flight, compression-link, or atmospheric simulations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


FAMILIES = (
    "clean",
    "gaussian_blur",
    "motion_blur",
    "sensor_noise",
    "reduced_resolution",
    "jpeg",
    "contrast_brightness",
    "rgb_haze",
)


@dataclass(frozen=True)
class CorruptionConfig:
    family: str = "clean"
    severity: str = "clean"
    gaussian_radius: float = 0.0
    motion_length: int = 1
    motion_angle_degrees: float = 0.0
    noise_sigma: float = 0.0
    resolution_scale: float = 1.0
    jpeg_quality: int = 95
    contrast_factor: float = 1.0
    brightness_factor: float = 1.0
    haze_strength: float = 0.0
    seed: int = 20261202

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"Unsupported corruption family: {self.family}")
        if self.gaussian_radius < 0 or self.noise_sigma < 0:
            raise ValueError("Blur radius and noise sigma must be non-negative")
        if self.motion_length < 1 or self.motion_length % 2 == 0:
            raise ValueError("Motion kernel length must be a positive odd integer")
        if self.motion_angle_degrees % 180 not in {0, 90}:
            raise ValueError("The bounded implementation supports 0 or 90 degree motion blur")
        if not 0 < self.resolution_scale <= 1:
            raise ValueError("Resolution scale must be in (0, 1]")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("JPEG quality must be in [1, 100]")
        if self.contrast_factor <= 0 or self.brightness_factor <= 0:
            raise ValueError("Contrast and brightness factors must be positive")
        if not 0 <= self.haze_strength < 1:
            raise ValueError("Haze strength must be in [0, 1)")


PRIMARY_RGB_CONFIGS = (
    CorruptionConfig(),
    CorruptionConfig("gaussian_blur", "radius1", gaussian_radius=1.0),
    CorruptionConfig("motion_blur", "length7_angle0", motion_length=7),
    CorruptionConfig("sensor_noise", "sigma0.03", noise_sigma=0.03),
    CorruptionConfig("reduced_resolution", "scale0.50", resolution_scale=0.50),
    CorruptionConfig("jpeg", "quality40", jpeg_quality=40),
    CorruptionConfig(
        "contrast_brightness", "contrast0.65_brightness0.85",
        contrast_factor=0.65, brightness_factor=0.85,
    ),
    CorruptionConfig("rgb_haze", "strength0.35", haze_strength=0.35),
)

PRIMARY_THERMAL_CONFIGS = tuple(
    config for config in PRIMARY_RGB_CONFIGS if config.family != "rgb_haze"
)


def config_dict(config: CorruptionConfig) -> dict[str, object]:
    return asdict(config)


def config_id(config: CorruptionConfig) -> str:
    return f"{config.family}__{config.severity}"


def _uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _seed(config: CorruptionConfig, sample_key: str | int) -> int:
    digest = sha256(f"{config.seed}|{sample_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _motion_blur(array: np.ndarray, length: int, angle_degrees: float) -> np.ndarray:
    axis = 1 if angle_degrees % 180 == 0 else 0
    padding = [(0, 0)] * array.ndim
    padding[axis] = (length // 2, length // 2)
    padded = np.pad(array.astype(np.float32), padding, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, length, axis=axis)
    return windows.mean(axis=-1)


def _restore_mode(array: np.ndarray, mode: str) -> Image.Image:
    if mode == "L":
        if array.ndim == 3:
            array = array[..., 0]
        return Image.fromarray(_uint8(array), mode="L")
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    return Image.fromarray(_uint8(array), mode="RGB")


def apply_corruption(
    image: Image.Image,
    config: CorruptionConfig,
    *,
    sample_key: str | int,
    modality: str,
) -> Image.Image:
    """Apply one corruption without changing dimensions or source image data."""

    if modality not in {"rgb", "thermal"}:
        raise ValueError("modality must be rgb or thermal")
    if config.family == "rgb_haze" and modality != "rgb":
        raise ValueError("RGB haze is intentionally unsupported for thermal imagery")
    mode = "RGB" if modality == "rgb" else "L"
    source = image.convert(mode)
    if config.family == "clean":
        return source.copy()
    if config.family == "gaussian_blur":
        return source.filter(ImageFilter.GaussianBlur(radius=config.gaussian_radius))
    array = np.asarray(source, dtype=np.uint8)
    if config.family == "motion_blur":
        transformed = _motion_blur(
            array, config.motion_length, config.motion_angle_degrees
        )
        return _restore_mode(transformed, mode)
    if config.family == "sensor_noise":
        rng = np.random.default_rng(_seed(config, sample_key))
        noise = rng.normal(0.0, config.noise_sigma * 255.0, size=array.shape)
        return _restore_mode(array.astype(np.float32) + noise, mode)
    if config.family == "reduced_resolution":
        width, height = source.size
        reduced = source.resize(
            (max(1, round(width * config.resolution_scale)),
             max(1, round(height * config.resolution_scale))),
            Image.Resampling.BOX,
        )
        return reduced.resize((width, height), Image.Resampling.BILINEAR)
    if config.family == "jpeg":
        buffer = BytesIO()
        source.save(buffer, format="JPEG", quality=config.jpeg_quality, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert(mode).copy()
    if config.family == "contrast_brightness":
        transformed = ImageEnhance.Contrast(source).enhance(config.contrast_factor)
        return ImageEnhance.Brightness(transformed).enhance(config.brightness_factor)
    if config.family == "rgb_haze":
        values = array.astype(np.float32)
        transmission = 1.0 - config.haze_strength
        return _restore_mode(values * transmission + 255.0 * (1.0 - transmission), mode)
    raise AssertionError(config.family)


def performance_retention(clean: float, corrupted: float) -> dict[str, float | None]:
    return {
        "absolute_change": corrupted - clean,
        "retention": corrupted / clean if clean != 0 else None,
    }
