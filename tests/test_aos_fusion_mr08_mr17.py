"""Unit tests for Youssef & Bimber (2024) fusion preprocessing and MR-08/MR-17 invariants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from forestpersons.aos_fusion import (
    BimberVGG19FusionEngine,
    fusion_strategy_new_vectorized,
    mutual_information_20bin,
    simple_aligned_fusion,
    tikhonov_lowpass_highpass,
)


def _reference_loop_fusion_strategy_new(feat_a: np.ndarray, source_a: np.ndarray, unit: int) -> np.ndarray:
    """Original nested loop from Zenodo 10450971 Code.zip/models/utils.py."""
    m1, n1 = source_a.shape[:2]
    m, n = feat_a.shape
    weight = np.zeros((m1, n1), dtype=np.float64)
    for i in range(1, m):
        for j in range(1, n):
            a1 = feat_a[i - 1 : i + 2, j - 1 : j + 2].sum() / 9.0
            r0, r1 = (i - 2) * unit + 1, (i - 1) * unit + 1
            c0, c1 = (j - 2) * unit + 1, (j - 1) * unit + 1
            if r0 >= 0 and c0 >= 0:
                weight[r0:r1, c0:c1] = a1
            elif r1 > 0 and c1 > 0:
                weight[max(0, r0) : r1, max(0, c0) : c1] = a1
    weight = (weight - weight.min()) / max(1e-12, weight.max() - weight.min())
    src = (source_a - source_a.min()) / max(1e-12, source_a.max() - source_a.min())
    return src * weight[:, :, None] if src.ndim == 3 else src * weight


def test_tikhonov_lowpass_highpass_exact_reconstruction() -> None:
    rng = np.random.default_rng(42)
    img = rng.random((64, 64), dtype=np.float32)
    low, high = tikhonov_lowpass_highpass(img, lda=5.0, npad=16)
    assert low.shape == img.shape
    assert high.shape == img.shape
    np.testing.assert_allclose(low + high, img, atol=1e-5)
    # Lowpass must strictly reduce spatial gradient energy
    grad_in = np.mean(np.abs(np.diff(img, axis=0)))
    grad_low = np.mean(np.abs(np.diff(low, axis=0)))
    assert grad_low < grad_in


@pytest.mark.parametrize("unit", [1, 2])
def test_vectorized_fusion_strategy_matches_original_loop(unit: int) -> None:
    rng = np.random.default_rng(123 + unit)
    feat = rng.random((32 // unit, 32 // unit))
    src = rng.random((32, 32))
    out_vec = fusion_strategy_new_vectorized(feat, src, unit)
    out_ref = _reference_loop_fusion_strategy_new(feat, src, unit)
    np.testing.assert_allclose(out_vec, out_ref, atol=1e-12)


def test_fusion_engines_reject_shape_mismatch_and_produce_valid_uint8() -> None:
    engine = BimberVGG19FusionEngine(torch.device("cpu"), pretrained=False)
    rng = np.random.default_rng(7)
    vis = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    ir = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    integ = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    out3 = engine.fuse_exact_3ch(vis, ir, integ)
    assert out3.shape == (64, 64, 3) and out3.dtype == np.uint8

    out2 = engine.fuse_thermal_single_and_integral(ir, ir)
    assert out2.shape == (64, 64) and out2.dtype == np.uint8

    simple = simple_aligned_fusion(ir, ir, alpha=0.5)
    np.testing.assert_array_equal(simple, ir)

    assert mutual_information_20bin(ir, ir) > 0.0

    # Coordinate/shape compatibility guard
    bad_ir = rng.integers(0, 256, size=(32, 64), dtype=np.uint8)
    with pytest.raises(ValueError):
        engine.fuse_exact_3ch(vis, bad_ir, integ)
    with pytest.raises(ValueError):
        engine.fuse_thermal_single_and_integral(ir, bad_ir)
    with pytest.raises(ValueError):
        simple_aligned_fusion(ir, bad_ir)
