"""Youssef & Bimber (2024) Single + Integral Multispectral Fusion (DOI: 10.3390/rs16040673).

Provides:
1. Exact MPS/CPU/CUDA-portable reproduction of the released ``Fusion.fuse_best``
   algorithm (Zenodo 10450971 ``Code.zip``, MIT license): frozen ImageNet VGG19
   ``features[2]``/``features[7]`` L1 saliency + Fourier-domain Tikhonov lowpass/highpass
   decomposition (``lda=5, npad=16``) + 3x3 box-average saliency upsampling for
   3 spatially registered inputs ``(single_rgb, thermal_integral, rgb_integral)``.
2. Clearly separated 2-input thermal-only adaptation (``fuse_thermal_single_and_integral``)
   and simple aligned baseline (``simple_aligned_fusion``) for matched thermal pairs.

Important: Neither function performs geometric registration. Callers MUST verify
spatial alignment and coordinate-system compatibility before fusing images or
evaluating bounding boxes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torchvision.models import VGG19_Weights, vgg19


def tikhonov_lowpass_highpass(
    image: np.ndarray,
    lda: float = 5.0,
    npad: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form 2D symmetric-padded Fourier Tikhonov base/detail decomposition.

    Mathematically equivalent to ``sporco.signal.tikhonov_filter(s, lda=5, npad=16)``
    without requiring the ``sporco`` C/FFTW stack.
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input image contains non-finite values")
    pad_spec = ((npad, npad), (npad, npad)) + ((0, 0),) * (arr.ndim - 2)
    padded = np.pad(arr, pad_spec, mode="symmetric")
    h, w = padded.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    grad_sq = 4.0 * (np.sin(np.pi * fy) ** 2 + np.sin(np.pi * fx) ** 2)
    filt = (1.0 / (1.0 + float(lda) * grad_sq)).astype(np.float32)
    if padded.ndim == 3:
        filt = filt[:, :, None]
    low_pad = np.fft.ifft2(np.fft.fft2(padded, axes=(0, 1)) * filt, axes=(0, 1)).real.astype(np.float32)
    low = low_pad[npad : npad + arr.shape[0], npad : npad + arr.shape[1]]
    high = arr - low
    return low, high


def _l1_feature_map(feat_hwc: np.ndarray) -> np.ndarray:
    l1 = np.sum(np.abs(feat_hwc), axis=2).astype(np.float64)
    lo, hi = float(l1.min()), float(l1.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(l1)
    return (l1 - lo) / (hi - lo)


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float64)
    lo, hi = float(arr_f.min()), float(arr_f.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(arr_f)
    return (arr_f - lo) / (hi - lo)


def fusion_strategy_new_vectorized(
    feat_a: np.ndarray,
    source_a: np.ndarray,
    unit: int,
) -> np.ndarray:
    """Exact vectorized match to Youssef & Bimber ``utils.fusion_strategy_New``."""
    m1, n1 = source_a.shape[:2]
    m, n = feat_a.shape
    if m < 2 or n < 2:
        raise ValueError(f"Feature map too small for 3x3 pooling: {feat_a.shape}")
    avg = np.zeros((m - 1, n - 1), dtype=np.float64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r_lo, r_hi = max(0, 1 + dy), min(m, m + dy)
            c_lo, c_hi = max(0, 1 + dx), min(n, n + dx)
            dst_r0 = r_lo - (1 + dy)
            dst_c0 = c_lo - (1 + dx)
            avg[dst_r0 : dst_r0 + (r_hi - r_lo), dst_c0 : dst_c0 + (c_hi - c_lo)] += feat_a[r_lo:r_hi, c_lo:c_hi]
    avg /= 9.0

    weight = np.zeros((m1, n1), dtype=np.float64)
    if unit == 1:
        rmax = min(m1, m - 1)
        cmax = min(n1, n - 1)
        weight[0:rmax, 0:cmax] = avg[0:rmax, 0:cmax]
    else:
        up = np.repeat(np.repeat(avg, unit, axis=0), unit, axis=1)
        shift = unit - 1
        h_copy = min(m1, up.shape[0] - shift)
        w_copy = min(n1, up.shape[1] - shift)
        if h_copy > 0 and w_copy > 0:
            weight[0:h_copy, 0:w_copy] = up[shift : shift + h_copy, shift : shift + w_copy]

    weight = _minmax_norm(weight)
    src = _minmax_norm(source_a)
    if src.ndim == 3:
        return src * weight[:, :, None]
    return src * weight


def _to_rgb_float01(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.dstack([arr, arr, arr])
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return np.clip(arr, 0.0, 1.0)


def _to_gray_float01(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.ndim == 3:
        arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return np.clip(arr, 0.0, 1.0)


class BimberVGG19FusionEngine:
    """Reusable frozen VGG19 saliency fusion engine (CPU / MPS / CUDA)."""

    RELU_INDICES: tuple[int, int] = (2, 7)
    UNIT_SCALES: tuple[int, int] = (1, 2)

    def __init__(self, device: torch.device, *, pretrained: bool = True) -> None:
        self.device = device
        weights = VGG19_Weights.DEFAULT if pretrained else None
        self.features = vgg19(weights=weights).features[:8].to(device).eval()

    def _saliency_weight(self, image_float: np.ndarray, detail_map: np.ndarray) -> np.ndarray:
        if image_float.ndim == 2:
            arr3 = np.dstack([image_float, image_float, image_float])
        else:
            arr3 = image_float
        tensor = torch.from_numpy(
            np.ascontiguousarray(np.transpose(arr3, (2, 0, 1))[None, ...], dtype=np.float32)
        ).to(self.device)
        outs: list[np.ndarray] = []
        with torch.inference_mode():
            x = tensor
            for idx, layer in enumerate(self.features):
                x = layer(x)
                if idx in self.RELU_INDICES:
                    outs.append(np.transpose(x[0].detach().cpu().numpy(), (1, 2, 0)))
        feats = [_l1_feature_map(o) for o in outs]
        combined = sum(
            fusion_strategy_new_vectorized(feats[k], detail_map, unit)
            for k, unit in enumerate(self.UNIT_SCALES)
        )
        return _minmax_norm(combined).astype(np.float32)

    def fuse_exact_3ch(
        self,
        single_rgb: np.ndarray,
        thermal_integral: np.ndarray,
        rgb_integral: np.ndarray,
    ) -> np.ndarray:
        """Exact reproduction of Youssef & Bimber (2024) ``Fusion.fuse_best``.

        Inputs must already be spatially aligned with identical (H, W).
        Returns uint8 RGB image clipped to [0, 255].
        """
        vis = _to_rgb_float01(single_rgb)
        ir = _to_rgb_float01(thermal_integral)
        integ = _to_rgb_float01(rgb_integral)
        if not (vis.shape[:2] == ir.shape[:2] == integ.shape[:2]):
            raise ValueError(
                f"Inputs must share spatial shape; got vis={vis.shape}, ir={ir.shape}, integ={integ.shape}"
            )
        integ_gray = _to_gray_float01(integ)
        _, ir_high = tikhonov_lowpass_highpass(ir)
        _, in_high = tikhonov_lowpass_highpass(integ_gray)

        w_in = self._saliency_weight(integ_gray, in_high)
        w_ir = self._saliency_weight(ir, ir_high)

        fused = (w_in[:, :, None] * integ) + vis + (w_ir * ir + ir_high)
        return np.clip(fused * 255.0, 0.0, 255.0).astype(np.uint8)

    def fuse_thermal_single_and_integral(
        self,
        single_thermal: np.ndarray,
        integral_thermal: np.ndarray,
    ) -> np.ndarray:
        """Adapted 2-input thermal-only Single + Integral fusion (clearly distinct from 3ch original).

        Preserves single-view thermal base detail while injecting VGG19-weighted
        occlusion-suppressed integral thermal saliency + Tikhonov highpass detail.
        Both inputs MUST be spatially aligned in the same coordinate frame.
        Returns uint8 grayscale image in [0, 255].
        """
        s_gray = _to_gray_float01(single_thermal)
        i_gray = _to_gray_float01(integral_thermal)
        if s_gray.shape != i_gray.shape:
            raise ValueError(
                f"Thermal inputs must share spatial shape; got single={s_gray.shape}, integral={i_gray.shape}"
            )
        _, i_high = tikhonov_lowpass_highpass(i_gray)
        w_i = self._saliency_weight(i_gray, i_high)
        fused = s_gray + (w_i * i_gray + i_high)
        return np.clip(fused * 255.0, 0.0, 255.0).astype(np.uint8)


def simple_aligned_fusion(
    single_thermal: np.ndarray,
    integral_thermal: np.ndarray,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """Simple aligned 2-input baseline: ``alpha * single + (1 - alpha) * integral``."""
    s_gray = _to_gray_float01(single_thermal)
    i_gray = _to_gray_float01(integral_thermal)
    if s_gray.shape != i_gray.shape:
        raise ValueError(f"Shape mismatch: single={s_gray.shape}, integral={i_gray.shape}")
    fused = float(alpha) * s_gray + (1.0 - float(alpha)) * i_gray
    return np.clip(fused * 255.0, 0.0, 255.0).astype(np.uint8)


def mutual_information_20bin(image1: np.ndarray, image2: np.ndarray) -> float:
    """20-bin histogram mutual information matching Youssef & Bimber ``evaluate.py``."""
    a = np.asarray(image1, dtype=np.float64).ravel()
    b = np.asarray(image2, dtype=np.float64).ravel()
    hist_2d, _, _ = np.histogram2d(a, b, bins=20)
    pxy = hist_2d / max(1.0, float(hist_2d.sum()))
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    px_py = px[:, None] * py[None, :]
    eps = float(np.finfo(np.float64).eps)
    return float(np.sum(pxy * np.log((pxy + eps) / (px_py + eps))))


def verify_exact_reproduction_on_official_demos(
    code_root: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Run ``BimberVGG19FusionEngine.fuse_exact_3ch`` on official demos 1..6 and compare to saved results."""
    import time
    from pathlib import Path
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    root = Path(code_root)
    eval_dir = root / "data/Evaluate"
    ref_dir = root / "results/Fusion"
    engine = BimberVGG19FusionEngine(device, pretrained=True)

    rows = []
    t_total = 0.0
    for idx in range(1, 7):
        vis = np.asarray(Image.open(eval_dir / f"RGB/{idx}.jpg").convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
        ir = np.asarray(Image.open(eval_dir / f"Thermal_Integral/{idx}.png").convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
        integ = np.asarray(Image.open(eval_dir / f"RGB_Integral/{idx}.png").convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
        ref = np.asarray(Image.open(ref_dir / f"{idx}.png").convert("RGB"))
        t0 = time.perf_counter()
        pred = engine.fuse_exact_3ch(vis, ir, integ)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        t_total += dt
        rows.append(
            {
                "demo_id": idx,
                "psnr_vs_official_db": float(peak_signal_noise_ratio(ref, pred, data_range=255)),
                "ssim_vs_official": float(structural_similarity(ref, pred, channel_axis=2, data_range=255)),
                "mae_255": float(np.abs(ref.astype(np.float32) - pred.astype(np.float32)).mean()),
                "mi_sum_pred": (
                    mutual_information_20bin(ir, pred)
                    + mutual_information_20bin(vis, pred)
                    + mutual_information_20bin(integ, pred)
                ),
                "mi_sum_official": (
                    mutual_information_20bin(ir, ref)
                    + mutual_information_20bin(vis, ref)
                    + mutual_information_20bin(integ, ref)
                ),
                "latency_ms": dt * 1000.0,
            }
        )
    return {
        "device": str(device),
        "mean_latency_ms": (t_total / max(1, len(rows))) * 1000.0,
        "demos": rows,
    }
