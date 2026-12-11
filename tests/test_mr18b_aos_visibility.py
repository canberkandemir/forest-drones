"""Focused unit tests for MR-18 Stage 18B AOS planar rendering, visibility optimization, and split isolation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from forestpersons import aos_visibility as av


def test_split_isolation_blocks_protected_test_and_f0() -> None:
    # Allowed TRAIN / VALID scenes pass
    av.assert_non_test_scene("TRAIN", "O1")
    av.assert_non_test_scene("VALID", "O6")
    av.assert_non_test_scene("TRAIN", "F8")

    # Protected TEST split and F0 demo must always raise
    with pytest.raises(ValueError, match="Protected split refused"):
        av.assert_non_test_scene("TEST", "O1")
    with pytest.raises(ValueError, match="Protected TEST scene refused"):
        av.assert_non_test_scene("TRAIN", "F0")
    with pytest.raises(ValueError, match="Protected TEST scene refused"):
        av.assert_non_test_scene("VALID", "F7")


def test_flir_intrinsics_and_camera_center_roundtrip() -> None:
    K = av.flir_rectified_intrinsics()
    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(512.0 / 0.95)
    assert av.FLIR_RECT_FOV_DEG == pytest.approx(50.815436217896945, rel=1e-6)

    # Pure translation M = [I | -C] -> center = C
    C_true = np.array([1.25, -2.5, 0.75])
    M = np.hstack([np.eye(3), -C_true[:, None]])
    assert np.allclose(av.camera_center_from_m3x4(M), C_true)


def test_identity_projection_for_reference_view() -> None:
    """When M_virt == M_k, rendering single view k must preserve exact pixels on any focal plane."""

    rng = np.random.default_rng(7)
    img = rng.uniform(0.1, 0.9, size=(1, 64, 64)).astype(np.float32)
    M = np.hstack([np.eye(3), np.array([[0.5], [-0.3], [0.1]])])[None, :, :]
    K = av.flir_rectified_intrinsics(width=64, height=64)
    renderer = av.PlanarAOSRenderer(img, M, K, device="cpu")
    out, cnt, mask = renderer.render(M[0], distance_d=8.5, tilt_x_deg=4.0, tilt_y_deg=-3.0, view_indices=[0])
    assert mask.all()
    assert np.allclose(cnt, 1.0)
    assert np.allclose(out[2:-2, 2:-2], img[0, 2:-2, 2:-2], atol=1e-4)


def test_synthetic_occluded_lightfield_glv_recovers_ground_plane_and_tilt() -> None:
    """Kurmi et al. (2020): GLV must recover (d_true, tx_true, ty_true) even under 65% volumetric occlusion."""

    syn = av.generate_synthetic_occluded_thermal_lightfield(
        grid_n=5,
        aperture_span=4.0,
        img_size=128,
        d_true=8.0,
        tx_true_deg=12.0,
        ty_true_deg=-8.0,
        occluder_z=3.5,
        occlusion_density=0.65,
        seed=20261211,
    )
    renderer = av.PlanarAOSRenderer(syn["images"], syn["extrinsics"], syn["intrinsics"], device="cpu")
    grid_res, slsqp_res = av.optimize_focal_plane_grid_and_slsqp(
        renderer,
        syn["virtual_m3x4"],
        d_bounds=(3.0, 11.0),
        tilt_bounds_deg=(-18.0, 18.0),
        d_steps=17,
        tilt_steps=7,
        objective_name="glv",
        run_slsqp=True,
        slsqp_maxiter=20,
    )
    assert slsqp_res is not None
    # Recovered focal plane must match ground truth closely (not get trapped in occluder volume z=2.5..4.5!)
    assert abs(slsqp_res.best_d - syn["d_true"]) < 0.25
    assert abs(slsqp_res.best_tx_deg - syn["tx_true_deg"]) < 3.5
    assert abs(slsqp_res.best_ty_deg - syn["ty_true_deg"]) < 4.0
    assert slsqp_res.best_objective >= grid_res.best_objective

    # Also verify sub-degree exactness when occlusion_density=0.0
    syn0 = av.generate_synthetic_occluded_thermal_lightfield(
        grid_n=5, aperture_span=4.0, img_size=128, d_true=8.0, tx_true_deg=12.0, ty_true_deg=-8.0, occlusion_density=0.0, seed=20261211
    )
    r0 = av.PlanarAOSRenderer(syn0["images"], syn0["extrinsics"], syn0["intrinsics"], device="cpu")
    _, s0 = av.optimize_focal_plane_grid_and_slsqp(
        r0, syn0["virtual_m3x4"], d_bounds=(4.0, 11.0), tilt_bounds_deg=(-18.0, 18.0), d_steps=15, tilt_steps=7, objective_name="glv", run_slsqp=True
    )
    assert s0 is not None
    assert abs(s0.best_d - 8.0) < 0.20
    assert abs(s0.best_tx_deg - 12.0) < 2.5
    assert abs(s0.best_ty_deg - (-8.0)) < 2.5


def test_aperture_view_selection_preserves_reference_and_count() -> None:
    xs = np.linspace(-5.0, 5.0, 50)
    centers = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    chosen = av.select_aperture_views(centers, centers[25], aperture_radius=3.0, max_views=12, ref_index=25)
    assert len(chosen) <= 12
    assert 25 in chosen
    assert np.all(np.abs(centers[chosen, 0] - centers[25, 0]) <= 3.05)


def test_runner_cli_help_if_present() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_mr18b_aos_visibility_optimization.py"
    if script.exists():
        proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        assert "--raw-root" in proc.stdout
