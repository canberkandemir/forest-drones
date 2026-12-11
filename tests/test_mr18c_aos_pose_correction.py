from __future__ import annotations

import numpy as np
import pytest
import torch

from forestpersons import aos_visibility as av
from forestpersons import aos_pose_correction as apc


def test_pose_transformations_and_error_metrics_roundtrip() -> None:
    """Verify world-to-camera / camera-to-world conventions and exact SO(3) / center error."""

    R0 = apc.euler_xyz_matrix_np(5.0, -3.0, 12.0)
    assert np.allclose(R0.T @ R0, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R0), 1.0, atol=1e-12)

    # PyTorch vs NumPy equivalence
    R_t = apc.euler_xyz_matrix_torch(torch.tensor(5.0), torch.tensor(-3.0), torch.tensor(12.0))
    assert np.allclose(R_t.numpy(), R0, atol=1e-6)

    C0 = np.array([1.5, -2.0, 0.25], dtype=np.float64)
    M0 = np.zeros((3, 4), dtype=np.float64)
    M0[:, :3] = R0
    M0[:, 3] = -R0 @ C0
    assert np.allclose(av.camera_center_from_m3x4(M0), C0, atol=1e-12)

    delta = np.array([0.20, -0.15, 0.10, 1.2, -0.8, 2.5], dtype=np.float64)
    M1 = apc.apply_local_pose_delta(M0, delta)
    err = apc.compute_pose_error(M1, M0)
    assert err["trans_err_3d"] == pytest.approx(float(np.linalg.norm(delta[:3])), abs=1e-9)

    dR = apc.euler_xyz_matrix_np(1.2, -0.8, 2.5)
    expected_rot_deg = np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    assert err["rot_err_deg"] == pytest.approx(expected_rot_deg, abs=1e-6)


def test_protected_test_scene_rejected_in_pose_correction() -> None:
    """Hard split-isolation guard must refuse TEST split and F0–F7/F9/F11."""

    syn = av.generate_synthetic_occluded_thermal_lightfield(grid_n=3, img_size=48, occlusion_density=0.0, seed=1)
    renderer = av.PlanarAOSRenderer(syn["images"], syn["extrinsics"], syn["intrinsics"], device="cpu")
    with pytest.raises(ValueError):
        apc.optimize_camera_poses_aos(
            renderer,
            syn["virtual_m3x4"],
            distance_d=syn["d_true"],
            view_indices=list(range(9)),
            anchor_index=syn["center_idx"],
            split="TEST",
            scene="F0",
        )
    with pytest.raises(ValueError):
        apc.optimize_camera_poses_aos(
            renderer,
            syn["virtual_m3x4"],
            distance_d=syn["d_true"],
            view_indices=list(range(9)),
            anchor_index=syn["center_idx"],
            split="TRAIN",
            scene="F0",
        )


def test_synthetic_translation_recovery_and_zero_error_stability() -> None:
    """Verify Kurmi et al. (2021) Nelder-Mead recovers perturbed poses and stays stable on exact poses."""

    syn = av.generate_synthetic_occluded_thermal_lightfield(
        grid_n=5,
        aperture_span=4.0,
        img_size=96,
        d_true=8.0,
        tx_true_deg=0.0,
        ty_true_deg=0.0,
        occlusion_density=0.40,
        seed=20261211,
    )
    anchor = syn["center_idx"]
    views = list(range(len(syn["extrinsics"])))

    # Ground-truth accurate-pose integral
    r_true = av.PlanarAOSRenderer(syn["images"], syn["extrinsics"], syn["intrinsics"], device="cpu")
    im_true, _, mask_true = r_true.render(syn["virtual_m3x4"], distance_d=syn["d_true"], view_indices=views)

    # 1. Zero-error control: must keep anchor exact and preserve high PSNR without blowing up poses
    cfg_zero = apc.PoseCorrectionConfig(
        mode="kurmi_3dof",
        solver="nelder_mead",
        passes=1,
        max_trans_xy=0.45,
        max_rot_z_deg=2.0,
        reg_trans=5e-4,
        reg_rot_deg=1e-5,
        nelder_mead_maxfev=40,
    )
    res_zero = apc.optimize_camera_poses_aos(
        r_true,
        syn["virtual_m3x4"],
        distance_d=syn["d_true"],
        view_indices=views,
        anchor_index=anchor,
        config=cfg_zero,
        split="TRAIN",
        scene="O1",
    )
    assert np.allclose(res_zero.corrected_extrinsics[anchor], syn["extrinsics"][anchor], atol=1e-12)
    err_zero = apc.compute_batch_pose_errors(res_zero.corrected_extrinsics, syn["extrinsics"], exclude_indices=[anchor])
    r_z = av.PlanarAOSRenderer(syn["images"], res_zero.corrected_extrinsics, syn["intrinsics"], device="cpu")
    im_z, _, _ = r_z.render(syn["virtual_m3x4"], distance_d=syn["d_true"], view_indices=views)
    fid_zero = apc.compute_reconstruction_fidelity(im_z, im_true, mask_true)
    # At 96px, 1 pixel = 0.0792 world units; zero-error control stays within ~1.2 px & high PSNR
    assert err_zero["mean_trans_err_xy"] < 0.12
    assert fid_zero["psnr_db"] > 35.0

    # 2. Perturbed XY translations: correction must reduce pose error AND raise PSNR against accurate integral
    perturbed, _ = apc.perturb_extrinsics(
        syn["extrinsics"],
        anchor_index=anchor,
        trans_sigma_xy=0.22,
        trans_sigma_z=0.0,
        rot_sigma_xy_deg=0.0,
        rot_sigma_z_deg=0.0,
        seed=42,
    )
    r_pert = av.PlanarAOSRenderer(syn["images"], perturbed, syn["intrinsics"], device="cpu")
    im_pert, _, _ = r_pert.render(syn["virtual_m3x4"], distance_d=syn["d_true"], view_indices=views)

    err_before = apc.compute_batch_pose_errors(perturbed, syn["extrinsics"], exclude_indices=[anchor])
    fid_before = apc.compute_reconstruction_fidelity(im_pert, im_true, mask_true)

    cfg_rec = apc.PoseCorrectionConfig(
        mode="kurmi_3dof",
        solver="nelder_mead",
        passes=2,
        max_trans_xy=0.55,
        max_rot_z_deg=2.0,
        reg_trans=5e-4,
        reg_rot_deg=1e-5,
        nelder_mead_maxfev=55,
    )
    res_rec = apc.optimize_camera_poses_aos(
        r_pert,
        syn["virtual_m3x4"],
        distance_d=syn["d_true"],
        view_indices=views,
        anchor_index=anchor,
        config=cfg_rec,
    )
    assert np.allclose(res_rec.corrected_extrinsics[anchor], syn["extrinsics"][anchor], atol=1e-12)

    r_corr = av.PlanarAOSRenderer(syn["images"], res_rec.corrected_extrinsics, syn["intrinsics"], device="cpu")
    im_corr, _, _ = r_corr.render(syn["virtual_m3x4"], distance_d=syn["d_true"], view_indices=views)
    err_after = apc.compute_batch_pose_errors(res_rec.corrected_extrinsics, syn["extrinsics"], exclude_indices=[anchor])
    fid_after = apc.compute_reconstruction_fidelity(im_corr, im_true, mask_true)

    assert err_after["mean_trans_err_xy"] < err_before["mean_trans_err_xy"] * 0.65
    assert fid_after["psnr_db"] > fid_before["psnr_db"] + 2.0
    assert res_rec.final_glv >= res_rec.initial_glv


def test_controlled_aperture_selector_decouples_radius_and_count() -> None:
    """Verify strict_radius enforces aperture span independently of requested view count."""

    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    radii = np.concatenate([np.full(20, 1.5), np.full(20, 4.5)])
    centers = np.stack([radii * np.cos(angles), radii * np.sin(angles), np.zeros(40)], axis=1)
    centers[0] = [0.0, 0.0, 0.0]

    idx_small, st_small = apc.select_aperture_views_controlled(
        centers, centers[0], aperture_radius=2.0, max_views=32, ref_index=0, strict_radius=True
    )
    assert st_small["realized_max_radius"] <= 2.0 + 1e-9
    assert st_small["realized_n"] == 20
    assert st_small["fallback_expanded"] is False
    assert 0 in idx_small

    idx_wide_n16, st_wide_n16 = apc.select_aperture_views_controlled(
        centers, centers[0], aperture_radius=5.0, max_views=16, ref_index=0, strict_radius=True
    )
    assert st_wide_n16["realized_n"] == 16
    assert st_wide_n16["realized_max_radius"] > 4.0
    assert 0 in idx_wide_n16
