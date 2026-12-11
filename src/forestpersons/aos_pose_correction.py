"""Camera pose error reduction for thermal Airborne Optical Sectioning (MR-18C).

Implements and audits Kurmi, Schedl & Bimber (IEEE GRSL 2021, DOI: 10.1109/LGRS.2021.3051718,
arXiv:2012.08606) in clean-room portable PyTorch / NumPy / SciPy (CPU, Apple MPS, CUDA):

1. Explicit world-to-camera (M = [R | t], p_cam = R P_w + t) and camera-to-world
   (C = -R^T t) pose transformations with exact SO(3) local Euler perturbations:
       R'(d) = R_z(rz) R_y(ry) R_x(rx) R
       C'(d) = C + R^T dt
       t'(d) = -R'(d) C'(d)
   with exact geodesic SO(3) rotation error and Euclidean camera-center error metrics.
2. Strict gauge anchoring: the central reference camera (virtual camera) is always frozen
   (delta_ref == 0) so global 6-DoF gauge freedom is eliminated and downstream annotation
   coordinates remain pixel-identical.
3. Exact paper reproduction (`solver="nelder_mead"`, `passes=1`) following Kurmi et al.
   (2021): sort non-reference views by descending single-view GLV, sequentially integrate
   views onto the cached planar Synthetic Focal Plane (SFP) world points P_world, and
   optimize per-view pose deltas via bounded/regularized Nelder-Mead maximizing GLV
   (equivalent to maximizing n * Var[X_n] at fixed step n) in:
   - `kurmi_3dof`: (dt_x, dt_y, dr_z) — paper's 3-DoF reduction.
   - `translation_only`: (dt_x, dt_y, dt_z).
   - `rotation_only`: (dr_x, dr_y, dr_z).
   - `full_6dof`: bounded & regularized 6-DoF (dt_x, dt_y, dt_z, dr_x, dr_y, dr_z).
4. Adapted differentiable PyTorch solver (`solver="grad_adam"`) with optional leave-one-out
   refinement pass (`passes=2`) to reduce early-view occlusion sensitivity under heavy
   foliage (D = 65–80%) while explicitly tracking exact pose error, reconstruction PSNR/SSIM,
   and GLV separately.
5. Controlled aperture-radius vs. view-count selection (`select_aperture_views_controlled`)
   and cross-viewpoint pose-correction reuse utilities.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import optimize

from .aos_visibility import (
    PlanarAOSRenderer,
    assert_non_test_scene,
    camera_center_from_m3x4,
    compute_focus_metrics,
)

POSE_MODES = frozenset({"kurmi_3dof", "translation_only", "rotation_only", "full_6dof"})

# Active parameter indices inside 6-vector [dt_x, dt_y, dt_z, dr_x_deg, dr_y_deg, dr_z_deg]
MODE_ACTIVE_INDICES: dict[str, tuple[int, ...]] = {
    "kurmi_3dof": (0, 1, 5),
    "translation_only": (0, 1, 2),
    "rotation_only": (3, 4, 5),
    "full_6dof": (0, 1, 2, 3, 4, 5),
}


def euler_xyz_matrix_np(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Exact SO(3) rotation matrix ``R_z(rz) @ R_y(ry) @ R_x(rx)`` in float64."""

    ax = math.radians(float(rx_deg))
    ay = math.radians(float(ry_deg))
    az = math.radians(float(rz_deg))
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def euler_xyz_matrix_torch(rx_deg: torch.Tensor, ry_deg: torch.Tensor, rz_deg: torch.Tensor) -> torch.Tensor:
    """Differentiable SO(3) rotation matrix ``R_z(rz) @ R_y(ry) @ R_x(rx)`` (3x3)."""

    deg2rad = math.pi / 180.0
    ax = rx_deg * deg2rad
    ay = ry_deg * deg2rad
    az = rz_deg * deg2rad
    cx, sx = torch.cos(ax), torch.sin(ax)
    cy, sy = torch.cos(ay), torch.sin(ay)
    cz, sz = torch.cos(az), torch.sin(az)
    zero = torch.zeros_like(ax)
    one = torch.ones_like(ax)

    Rx = torch.stack(
        [
            torch.stack([one, zero, zero]),
            torch.stack([zero, cx, -sx]),
            torch.stack([zero, sx, cx]),
        ]
    )
    Ry = torch.stack(
        [
            torch.stack([cy, zero, sy]),
            torch.stack([zero, one, zero]),
            torch.stack([-sy, zero, cy]),
        ]
    )
    Rz = torch.stack(
        [
            torch.stack([cz, -sz, zero]),
            torch.stack([sz, cz, zero]),
            torch.stack([zero, zero, one]),
        ]
    )
    return Rz @ Ry @ Rx


def apply_local_pose_delta(m3x4: np.ndarray, delta6: Sequence[float] | np.ndarray) -> np.ndarray:
    """Apply camera-frame 6-DoF delta ``[dt_x, dt_y, dt_z, dr_x_deg, dr_y_deg, dr_z_deg]`` to ``M=[R|t]``.

    Convention:
    - ``M = [R | t]`` maps world points to camera coordinates ``p_cam = R P_w + t``.
    - Camera center in world coordinates is ``C = -R^T t``.
    - Local translation shifts center in the camera's local axes: ``C' = C + R^T dt``.
    - Local rotation updates camera orientation: ``R' = R_euler(dr_x, dr_y, dr_z) @ R``.
    - Resulting world-to-camera translation is ``t' = -R' C'``.
    """

    m = np.asarray(m3x4, dtype=np.float64)
    if m.shape != (3, 4):
        raise ValueError(f"Expected 3x4 matrix, got {m.shape}")
    d = np.asarray(delta6, dtype=np.float64).reshape(6)
    R = m[:, :3]
    C = camera_center_from_m3x4(m)
    dR = euler_xyz_matrix_np(d[3], d[4], d[5])
    R_new = dR @ R
    C_new = C + R.T @ d[:3]
    t_new = -R_new @ C_new
    out = np.zeros((3, 4), dtype=np.float64)
    out[:, :3] = R_new
    out[:, 3] = t_new
    return out


def compute_pose_error(m_est: np.ndarray, m_true: np.ndarray) -> dict[str, float]:
    """Compute exact Euclidean camera-center error and geodesic SO(3) rotation error (deg)."""

    me = np.asarray(m_est, dtype=np.float64)
    mt = np.asarray(m_true, dtype=np.float64)
    ce = camera_center_from_m3x4(me)
    ct = camera_center_from_m3x4(mt)
    diff = ce - ct
    R_rel = me[:, :3] @ mt[:, :3].T
    cos_ang = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    rot_err_deg = math.degrees(math.acos(cos_ang))
    return {
        "trans_err_3d": float(np.linalg.norm(diff)),
        "trans_err_xy": float(np.linalg.norm(diff[:2])),
        "trans_err_z": float(abs(diff[2])),
        "rot_err_deg": float(rot_err_deg),
    }


def compute_batch_pose_errors(
    extrinsics_est: np.ndarray,
    extrinsics_true: np.ndarray,
    *,
    exclude_indices: Sequence[int] = (),
) -> dict[str, float]:
    """Aggregate pose errors across views (excluding frozen anchor index if specified)."""

    excl = set(int(i) for i in exclude_indices)
    errs = [
        compute_pose_error(extrinsics_est[i], extrinsics_true[i])
        for i in range(len(extrinsics_true))
        if i not in excl
    ]
    if not errs:
        return {
            "mean_trans_err_3d": 0.0,
            "mean_trans_err_xy": 0.0,
            "mean_trans_err_z": 0.0,
            "mean_rot_err_deg": 0.0,
            "max_trans_err_3d": 0.0,
            "max_rot_err_deg": 0.0,
        }
    return {
        "mean_trans_err_3d": float(np.mean([e["trans_err_3d"] for e in errs])),
        "mean_trans_err_xy": float(np.mean([e["trans_err_xy"] for e in errs])),
        "mean_trans_err_z": float(np.mean([e["trans_err_z"] for e in errs])),
        "mean_rot_err_deg": float(np.mean([e["rot_err_deg"] for e in errs])),
        "max_trans_err_3d": float(np.max([e["trans_err_3d"] for e in errs])),
        "max_rot_err_deg": float(np.max([e["rot_err_deg"] for e in errs])),
    }


def perturb_extrinsics(
    extrinsics_true: np.ndarray,
    *,
    anchor_index: int,
    trans_sigma_xy: float = 0.0,
    trans_sigma_z: float = 0.0,
    rot_sigma_xy_deg: float = 0.0,
    rot_sigma_z_deg: float = 0.0,
    seed: int = 20261211,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply zero-mean Gaussian camera pose perturbations while keeping ``anchor_index`` exact."""

    rng = np.random.default_rng(seed)
    n = len(extrinsics_true)
    perturbed = np.array(extrinsics_true, dtype=np.float64, copy=True)
    deltas = np.zeros((n, 6), dtype=np.float64)
    for i in range(n):
        if i == int(anchor_index):
            continue
        d = np.array(
            [
                rng.normal(0.0, trans_sigma_xy) if trans_sigma_xy > 0 else 0.0,
                rng.normal(0.0, trans_sigma_xy) if trans_sigma_xy > 0 else 0.0,
                rng.normal(0.0, trans_sigma_z) if trans_sigma_z > 0 else 0.0,
                rng.normal(0.0, rot_sigma_xy_deg) if rot_sigma_xy_deg > 0 else 0.0,
                rng.normal(0.0, rot_sigma_xy_deg) if rot_sigma_xy_deg > 0 else 0.0,
                rng.normal(0.0, rot_sigma_z_deg) if rot_sigma_z_deg > 0 else 0.0,
            ],
            dtype=np.float64,
        )
        deltas[i] = d
        perturbed[i] = apply_local_pose_delta(extrinsics_true[i], d)
    return perturbed, deltas


def compute_reconstruction_fidelity(
    pred_img: np.ndarray,
    ref_img: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MSE, PSNR, Pearson correlation, and global SSIM against an accurate-pose reference."""

    p = np.asarray(pred_img, dtype=np.float64)
    r = np.asarray(ref_img, dtype=np.float64)
    m = np.ones(p.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    pv = p[m]
    rv = r[m]
    if pv.size < 4:
        return {"mse": float("nan"), "psnr_db": float("nan"), "pearson_r": float("nan"), "ssim_global": float("nan")}
    mse = float(np.mean((pv - rv) ** 2))
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    std_p, std_r = float(np.std(pv)), float(np.std(rv))
    if std_p < 1e-12 or std_r < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(pv, rv)[0, 1])
    mu_p, mu_r = float(np.mean(pv)), float(np.mean(rv))
    cov_pr = float(np.mean((pv - mu_p) * (rv - mu_r)))
    c1, c2 = 0.01**2, 0.03**2
    ssim = float(((2.0 * mu_p * mu_r + c1) * (2.0 * cov_pr + c2)) / ((mu_p**2 + mu_r**2 + c1) * (std_p**2 + std_r**2 + c2)))
    return {"mse": mse, "psnr_db": psnr, "pearson_r": corr, "ssim_global": ssim}


def select_aperture_views_controlled(
    centers: np.ndarray,
    ref_center: np.ndarray,
    *,
    aperture_radius: float,
    max_views: int,
    ref_index: int | None = None,
    strict_radius: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Select up to ``max_views`` cameras within ``aperture_radius``, reporting actual aperture stats.

    Unlike naive nearest-neighbor fallback that silently expands the aperture when fewer than
    ``max_views`` exist inside ``aperture_radius``, this function optionally enforces
    ``strict_radius=True`` and always returns exact realized radius/count diagnostics so
    aperture radius and view count ``N`` can be analyzed independently.
    """

    pts = np.asarray(centers, dtype=np.float64)
    ref = np.asarray(ref_center, dtype=np.float64)
    dists = np.linalg.norm(pts[:, :2] - ref[:2], axis=1)
    eligible = np.where(dists <= float(aperture_radius))[0]
    fallback_expanded = False
    if len(eligible) < min(max_views, len(pts)) and not strict_radius:
        order = np.argsort(dists)
        eligible = np.sort(order[: min(max_views, len(pts))])
        fallback_expanded = True

    if len(eligible) == 0:
        eligible = np.array([int(np.argmin(dists))], dtype=np.int64)

    if len(eligible) > max_views:
        # Subsample evenly across eligible indices to preserve full aperture span
        pick = np.linspace(0, len(eligible) - 1, max_views, dtype=int)
        chosen = eligible[pick]
    else:
        chosen = eligible

    if ref_index is not None and int(ref_index) not in chosen:
        if len(chosen) >= max_views and len(chosen) > 0:
            chosen = np.unique(np.concatenate([chosen[:-1], [int(ref_index)]]))
        else:
            chosen = np.unique(np.concatenate([chosen, [int(ref_index)]]))

    chosen = np.asarray(chosen, dtype=np.int64)
    chosen_dists = dists[chosen]
    stats = {
        "requested_radius": float(aperture_radius),
        "requested_n": int(max_views),
        "eligible_in_radius": int(np.sum(dists <= float(aperture_radius))),
        "realized_n": int(len(chosen)),
        "realized_max_radius": float(chosen_dists.max()) if len(chosen_dists) else 0.0,
        "realized_mean_radius": float(chosen_dists.mean()) if len(chosen_dists) else 0.0,
        "fallback_expanded": bool(fallback_expanded),
    }
    return chosen, stats


@dataclass
class PoseCorrectionConfig:
    mode: str = "kurmi_3dof"  # kurmi_3dof | translation_only | rotation_only | full_6dof
    solver: str = "nelder_mead"  # nelder_mead (exact Kurmi 2021) | grad_adam (adapted differentiable)
    passes: int = 1  # 1 = exact sequential Kurmi 2021; 2 = sequential + leave-one-out refinement
    opt_stride: int = 1  # spatial downsample factor during optimization (1 for 128px, 2 for 512px)
    max_trans_xy: float = 0.35
    max_trans_z: float = 0.35
    max_rot_xy_deg: float = 2.0
    max_rot_z_deg: float = 2.5
    reg_trans: float = 5e-4  # quadratic regularization lambda_t on ||dt||^2 (suppresses ROI border overfitting)
    reg_rot_deg: float = 1e-5  # quadratic regularization lambda_r on ||dr_deg||^2
    min_roi_overlap: float = 0.70  # minimum fraction of fixed central ROI covered by candidate view
    nelder_mead_maxfev: int = 45
    grad_steps: int = 25
    grad_lr_trans: float = 0.03
    grad_lr_rot_deg: float = 0.15
    roi_margin_frac: float = 0.15


@dataclass
class PoseCorrectionResult:
    corrected_extrinsics: np.ndarray  # (N_total, 3, 4) — only view_indices updated, anchor unchanged
    deltas6_by_view: dict[int, np.ndarray]
    mode: str
    solver: str
    passes: int
    n_views_total: int
    n_views_updated: int
    anchor_index: int
    initial_glv: float
    final_glv: float
    initial_n_var: float
    final_n_var: float
    glv_gain_pct: float
    mean_delta_trans_3d: float
    max_delta_trans_3d: float
    mean_delta_rot_deg: float
    max_delta_rot_deg: float
    mean_view_roi_overlap: float
    min_view_roi_overlap: float
    total_evaluations: int
    opt_ms: float
    sequential_n_var_curve: list[float]


def _precompute_sfp_world_points(
    virtual_m3x4: np.ndarray,
    intrinsics_k: np.ndarray,
    *,
    height: int,
    width: int,
    distance_d: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
    stride: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Precompute 3D world points on SFP ``(d, tx, ty)`` at spatial stride ``stride``."""

    K_inv = np.linalg.inv(np.asarray(intrinsics_k, dtype=np.float64))
    Mv = np.asarray(virtual_m3x4, dtype=np.float64)
    Rv = Mv[:, :3]
    Cv = camera_center_from_m3x4(Mv)

    ys = np.arange(0, height, stride, dtype=np.float64)
    xs = np.arange(0, width, stride, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    h_s, w_s = int(yy.shape[0]), int(yy.shape[1])
    rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ K_inv.T  # (h_s, w_s, 3)

    ax = math.radians(float(tilt_x_deg))
    ay = math.radians(float(tilt_y_deg))
    n_cam = np.array(
        [math.sin(ay), -math.sin(ax) * math.cos(ay), math.cos(ax) * math.cos(ay)],
        dtype=np.float64,
    )
    denom = np.sum(rays * n_cam, axis=-1, keepdims=True)
    front_plane = denom[..., 0] > 1e-4
    lam = (float(distance_d) * float(n_cam[2])) / np.clip(denom, 1e-4, None)
    p_cam = lam * rays
    p_world = (p_cam.reshape(-1, 3) @ Rv) + Cv  # (h_s*w_s, 3)

    return (
        torch.from_numpy(p_world.astype(np.float32)).to(device),
        torch.from_numpy(front_plane).to(device),
        h_s,
        w_s,
    )


def _project_single_view_torch(
    img_11hw: torch.Tensor,
    R_base: torch.Tensor,
    C_base: torch.Tensor,
    K_t: torch.Tensor,
    P_world: torch.Tensor,
    front_plane: torch.Tensor,
    *,
    h_s: int,
    w_s: int,
    orig_h: int,
    orig_w: int,
    delta6: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably project one source image onto precomputed SFP ``P_world``."""

    dR = euler_xyz_matrix_torch(delta6[3], delta6[4], delta6[5])
    R_new = dR @ R_base
    C_new = C_base + R_base.T @ delta6[:3]
    t_new = -(R_new @ C_new)

    Pc = P_world @ R_new.T + t_new.unsqueeze(0)  # (HW_s, 3)
    z = Pc[:, 2:3]
    proj = Pc @ K_t.T
    uv = proj[:, :2] / z.clamp(min=1e-4)
    gx = (uv[:, 0] / float(orig_w - 1)) * 2.0 - 1.0
    gy = (uv[:, 1] / float(orig_h - 1)) * 2.0 - 1.0

    eps_b = 1e-4
    valid = (
        (z[:, 0] > 1e-4)
        & (gx >= -1.0 - eps_b)
        & (gx <= 1.0 + eps_b)
        & (gy >= -1.0 - eps_b)
        & (gy <= 1.0 + eps_b)
    ).reshape(h_s, w_s) & front_plane

    grid = torch.stack([gx.clamp(-1.0, 1.0), gy.clamp(-1.0, 1.0)], dim=-1).reshape(1, h_s, w_s, 2)
    sampled = F.grid_sample(
        img_11hw,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]
    vf = valid.float()
    return sampled * vf, vf


def optimize_camera_poses_aos(
    renderer: PlanarAOSRenderer,
    virtual_m3x4: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    view_indices: Sequence[int] | np.ndarray,
    anchor_index: int,
    config: PoseCorrectionConfig | None = None,
    split: str | None = None,
    scene: str | None = None,
) -> PoseCorrectionResult:
    """Optimize per-view camera poses for focus enhancement while keeping ``anchor_index`` frozen.

    Reproduces Kurmi, Schedl & Bimber (2021) sequential GLV-ordered optimization
    (``solver="nelder_mead", passes=1``) and also supports differentiable PyTorch
    refinement (``solver="grad_adam"``) and 2-pass leave-one-out refinement (``passes=2``).
    """

    if split is not None and scene is not None:
        assert_non_test_scene(split, scene)

    cfg = config or PoseCorrectionConfig()
    if cfg.mode not in POSE_MODES:
        raise ValueError(f"Unsupported pose correction mode: {cfg.mode!r}")
    if cfg.solver not in {"nelder_mead", "grad_adam"}:
        raise ValueError(f"Unsupported solver: {cfg.solver!r}")

    idx_arr = np.asarray(list(view_indices), dtype=np.int64)
    if int(anchor_index) not in idx_arr:
        raise ValueError(f"anchor_index={anchor_index} must be included in view_indices")

    t0 = time.perf_counter()
    device = renderer.device
    P_world, front_plane, h_s, w_s = _precompute_sfp_world_points(
        virtual_m3x4,
        renderer.K,
        height=renderer.height,
        width=renderer.width,
        distance_d=distance_d,
        tilt_x_deg=tilt_x_deg,
        tilt_y_deg=tilt_y_deg,
        stride=max(1, int(cfg.opt_stride)),
        device=device,
    )

    mh = max(2, int(round(h_s * cfg.roi_margin_frac)))
    mw = max(2, int(round(w_s * cfg.roi_margin_frac)))
    roi_mask = torch.zeros((h_s, w_s), dtype=torch.bool, device=device)
    roi_mask[mh : h_s - mh, mw : w_s - mw] = True
    roi_count = float(roi_mask.sum().item())

    # Precompute base projections (delta=0) for all selected views to measure initial GLV and sort order
    zero6 = torch.zeros(6, dtype=torch.float32, device=device)
    Rs_base: dict[int, torch.Tensor] = {}
    Cs_base: dict[int, torch.Tensor] = {}
    imgs_base: dict[int, torch.Tensor] = {}
    proj_cur: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    single_glv: dict[int, float] = {}

    with torch.inference_mode():
        acc_init = torch.zeros((h_s, w_s), dtype=torch.float32, device=device)
        cnt_init = torch.zeros((h_s, w_s), dtype=torch.float32, device=device)
        for v_idx in idx_arr:
            vi = int(v_idx)
            R_b = renderer._Rs_t[vi]
            C_b = torch.from_numpy(renderer.centers[vi].astype(np.float32)).to(device)
            img_b = renderer._imgs_t[vi : vi + 1]
            Rs_base[vi] = R_b
            Cs_base[vi] = C_b
            imgs_base[vi] = img_b
            s_v, m_v = _project_single_view_torch(
                img_b,
                R_b,
                C_b,
                renderer._K_t,
                P_world,
                front_plane,
                h_s=h_s,
                w_s=w_s,
                orig_h=renderer.height,
                orig_w=renderer.width,
                delta6=zero6,
            )
            proj_cur[vi] = (s_v, m_v)
            acc_init += s_v
            cnt_init += m_v
            # Single-view GLV for Kurmi et al. (2021) descending-GLV integration order
            valid_roi = (m_v > 0.5) & roi_mask
            if int(valid_roi.sum().item()) >= 16:
                single_glv[vi] = float(torch.var(s_v[valid_roi], unbiased=False).item())
            else:
                single_glv[vi] = 0.0

        init_integral = acc_init / cnt_init.clamp(min=1.0)
        initial_glv = float(torch.var(init_integral[roi_mask], unbiased=False).item())
        initial_n_var = float(len(idx_arr)) * initial_glv

    # Kurmi et al. (2021): anchor first, remaining views sorted by descending single-view GLV
    other_views = [int(v) for v in idx_arr if int(v) != int(anchor_index)]
    other_views.sort(key=lambda vi: single_glv[vi], reverse=True)
    ordered_views = [int(anchor_index)] + other_views

    active_idx = MODE_ACTIVE_INDICES[cfg.mode]
    bounds6 = np.array(
        [
            cfg.max_trans_xy,
            cfg.max_trans_xy,
            cfg.max_trans_z,
            cfg.max_rot_xy_deg,
            cfg.max_rot_xy_deg,
            cfg.max_rot_z_deg,
        ],
        dtype=np.float64,
    )
    active_bounds = bounds6[list(active_idx)]
    deltas6: dict[int, np.ndarray] = {int(v): np.zeros(6, dtype=np.float64) for v in idx_arr}
    eval_count = 0
    n_updated = 0
    seq_n_var_curve: list[float] = []

    def _expand_delta(x_active: np.ndarray) -> np.ndarray:
        d6 = np.zeros(6, dtype=np.float64)
        for k_pos, idx_c in enumerate(active_idx):
            d6[idx_c] = float(np.clip(x_active[k_pos], -bounds6[idx_c], bounds6[idx_c]))
        return d6

    def _regularization(d6: np.ndarray) -> float:
        return float(cfg.reg_trans * np.sum(d6[:3] ** 2) + cfg.reg_rot_deg * np.sum(d6[3:] ** 2))

    def _optimize_single_view(
        vi: int,
        acc_bg: torch.Tensor,
        cnt_bg: torch.Tensor,
        x0_active: np.ndarray,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, bool]:
        nonlocal eval_count
        R_b = Rs_base[vi]
        C_b = Cs_base[vi]
        img_b = imgs_base[vi]

        # Evaluate starting delta cleanly to guarantee monotone non-degradation
        d0 = _expand_delta(x0_active)
        with torch.inference_mode():
            s0, m0 = _project_single_view_torch(
                img_b, R_b, C_b, renderer._K_t, P_world, front_plane,
                h_s=h_s, w_s=w_s, orig_h=renderer.height, orig_w=renderer.width,
                delta6=torch.from_numpy(d0.astype(np.float32)).to(device),
            )
            ov0 = float((m0[roi_mask] > 0.5).float().mean().item())
            if ov0 < 0.25:
                return d0, s0, m0, False
            im0 = (acc_bg + s0) / (cnt_bg + m0).clamp(min=1.0)
            best_score = float(torch.var(im0[roi_mask], unbiased=False).item()) - _regularization(d0)
            best_d = d0.copy()
            best_s, best_m = s0, m0
            min_ov_req = min(cfg.min_roi_overlap, max(0.30, ov0 * 0.90))

        if cfg.solver == "nelder_mead":
            obj_scale = 1e4

            def neg_obj(x_a: np.ndarray) -> float:
                nonlocal eval_count
                eval_count += 1
                # Soft barrier outside physical bounds
                if np.any(np.abs(x_a) > active_bounds * 1.0001):
                    excess = float(np.sum(np.maximum(0.0, np.abs(x_a) - active_bounds) ** 2))
                    return 1e2 * excess
                d6 = _expand_delta(x_a)
                with torch.inference_mode():
                    sv, mv = _project_single_view_torch(
                        img_b, R_b, C_b, renderer._K_t, P_world, front_plane,
                        h_s=h_s, w_s=w_s, orig_h=renderer.height, orig_w=renderer.width,
                        delta6=torch.from_numpy(d6.astype(np.float32)).to(device),
                    )
                    ov = float((mv[roi_mask] > 0.5).float().mean().item())
                    if ov < min_ov_req:
                        return 10.0 * (min_ov_req - ov)
                    im = (acc_bg + sv) / (cnt_bg + mv).clamp(min=1.0)
                    sc = float(torch.var(im[roi_mask], unbiased=False).item()) - _regularization(d6)
                return -obj_scale * sc

            # Construct physically scaled initial simplex (Kurmi et al. 2021 Nelder-Mead)
            ndim = len(active_idx)
            simplex = np.tile(x0_active.reshape(1, ndim), (ndim + 1, 1)).astype(np.float64)
            for j, idx_c in enumerate(active_idx):
                step = 0.25 * bounds6[idx_c]
                simplex[j + 1, j] = np.clip(simplex[j + 1, j] + step, -bounds6[idx_c], bounds6[idx_c])

            res = optimize.minimize(
                neg_obj,
                x0=x0_active,
                method="Nelder-Mead",
                options={"initial_simplex": simplex, "maxfev": int(cfg.nelder_mead_maxfev), "xatol": 1e-3, "fatol": 1e-4},
            )
            cand_d = _expand_delta(res.x)
            with torch.inference_mode():
                sc_s, sc_m = _project_single_view_torch(
                    img_b, R_b, C_b, renderer._K_t, P_world, front_plane,
                    h_s=h_s, w_s=w_s, orig_h=renderer.height, orig_w=renderer.width,
                    delta6=torch.from_numpy(cand_d.astype(np.float32)).to(device),
                )
                ov_c = float((sc_m[roi_mask] > 0.5).float().mean().item())
                im_c = (acc_bg + sc_s) / (cnt_bg + sc_m).clamp(min=1.0)
                cand_score = float(torch.var(im_c[roi_mask], unbiased=False).item()) - _regularization(cand_d)
                if ov_c >= min_ov_req and cand_score > best_score + 1e-10:
                    return cand_d, sc_s, sc_m, True
            return best_d, best_s, best_m, False

        # Adapted differentiable PyTorch Adam solver (analytic gradients through grid_sample)
        param = torch.tensor(x0_active, dtype=torch.float32, device=device, requires_grad=True)
        lr_vec = torch.tensor(
            [cfg.grad_lr_trans if idx_c < 3 else cfg.grad_lr_rot_deg for idx_c in active_idx],
            dtype=torch.float32,
            device=device,
        )
        b_vec = torch.tensor(active_bounds, dtype=torch.float32, device=device)
        opt = torch.optim.Adam([param], lr=1.0)
        for _ in range(int(cfg.grad_steps)):
            eval_count += 1
            opt.zero_grad()
            clamped = torch.clamp(param, -b_vec, b_vec)
            d6_t = torch.zeros(6, dtype=torch.float32, device=device)
            for k_pos, idx_c in enumerate(active_idx):
                d6_t[idx_c] = clamped[k_pos]
            sv, mv = _project_single_view_torch(
                img_b, R_b, C_b, renderer._K_t, P_world, front_plane,
                h_s=h_s, w_s=w_s, orig_h=renderer.height, orig_w=renderer.width,
                delta6=d6_t,
            )
            ov = float((mv[roi_mask] > 0.5).float().mean().item())
            im = (acc_bg + sv) / (cnt_bg + mv).clamp(min=1.0)
            var_t = torch.var(im[roi_mask], unbiased=False)
            reg_t = cfg.reg_trans * torch.sum(d6_t[:3] ** 2) + cfg.reg_rot_deg * torch.sum(d6_t[3:] ** 2)
            loss = -(var_t - reg_t) * 1e4
            if ov >= min_ov_req:
                sc_val = float((var_t - reg_t).item())
                if sc_val > best_score + 1e-10:
                    best_score = sc_val
                    best_d = d6_t.detach().cpu().numpy().astype(np.float64)
                    best_s = sv.detach()
                    best_m = mv.detach()
            loss.backward()
            if param.grad is not None:
                param.grad.mul_(lr_vec)
            opt.step()
            with torch.no_grad():
                param.clamp_(-b_vec, b_vec)

        changed = float(np.linalg.norm(best_d - d0)) > 1e-7
        return best_d, best_s, best_m, changed

    # Pass 1: Sequential GLV-ordered integration (exact Kurmi et al. 2021 structure)
    acc_seq = proj_cur[int(anchor_index)][0].clone()
    cnt_seq = proj_cur[int(anchor_index)][1].clone()
    with torch.inference_mode():
        im1 = acc_seq / cnt_seq.clamp(min=1.0)
        seq_n_var_curve.append(float(torch.var(im1[roi_mask], unbiased=False).item()))

    for step_idx, vi in enumerate(ordered_views[1:], start=2):
        x0 = deltas6[vi][list(active_idx)]
        d_new, s_new, m_new, changed = _optimize_single_view(vi, acc_seq, cnt_seq, x0)
        deltas6[vi] = d_new
        proj_cur[vi] = (s_new, m_new)
        if changed:
            n_updated += 1
        acc_seq = acc_seq + s_new
        cnt_seq = cnt_seq + m_new
        with torch.inference_mode():
            im_n = acc_seq / cnt_seq.clamp(min=1.0)
            seq_n_var_curve.append(float(step_idx) * float(torch.var(im_n[roi_mask], unbiased=False).item()))

    # Optional Pass 2+: Leave-one-out refinement against the full occlusion-suppressed N-1 integral
    for _pass in range(1, max(1, int(cfg.passes))):
        for vi in ordered_views[1:]:
            s_old, m_old = proj_cur[vi]
            acc_bg = acc_seq - s_old
            cnt_bg = cnt_seq - m_old
            x0 = deltas6[vi][list(active_idx)]
            d_new, s_new, m_new, changed = _optimize_single_view(vi, acc_bg, cnt_bg, x0)
            if changed:
                deltas6[vi] = d_new
                proj_cur[vi] = (s_new, m_new)
                acc_seq = acc_bg + s_new
                cnt_seq = cnt_bg + m_new
                n_updated += 1

    with torch.inference_mode():
        final_integral = acc_seq / cnt_seq.clamp(min=1.0)
        final_glv = float(torch.var(final_integral[roi_mask], unbiased=False).item())
        final_n_var = float(len(idx_arr)) * final_glv
        overlaps = [float((proj_cur[int(v)][1][roi_mask] > 0.5).float().mean().item()) for v in idx_arr]

    corrected = np.array(renderer.extrinsics, dtype=np.float64, copy=True)
    trans_mags: list[float] = []
    rot_mags: list[float] = []
    for vi in ordered_views[1:]:
        corrected[vi] = apply_local_pose_delta(renderer.extrinsics[vi], deltas6[vi])
        trans_mags.append(float(np.linalg.norm(deltas6[vi][:3])))
        rot_mags.append(float(np.linalg.norm(deltas6[vi][3:])))

    # Anchor invariance assertion (hard gauge guarantee)
    if not np.allclose(corrected[int(anchor_index)], renderer.extrinsics[int(anchor_index)], atol=1e-12):
        raise RuntimeError("Anchor camera extrinsics drifted — gauge invariant violated.")

    opt_ms = (time.perf_counter() - t0) * 1000.0
    glv_gain_pct = 100.0 * (final_glv - initial_glv) / max(initial_glv, 1e-12)
    return PoseCorrectionResult(
        corrected_extrinsics=corrected,
        deltas6_by_view=deltas6,
        mode=cfg.mode,
        solver=cfg.solver,
        passes=int(cfg.passes),
        n_views_total=len(idx_arr),
        n_views_updated=int(n_updated),
        anchor_index=int(anchor_index),
        initial_glv=initial_glv,
        final_glv=final_glv,
        initial_n_var=initial_n_var,
        final_n_var=final_n_var,
        glv_gain_pct=float(glv_gain_pct),
        mean_delta_trans_3d=float(np.mean(trans_mags)) if trans_mags else 0.0,
        max_delta_trans_3d=float(np.max(trans_mags)) if trans_mags else 0.0,
        mean_delta_rot_deg=float(np.mean(rot_mags)) if rot_mags else 0.0,
        max_delta_rot_deg=float(np.max(rot_mags)) if rot_mags else 0.0,
        mean_view_roi_overlap=float(np.mean(overlaps)) if overlaps else 0.0,
        min_view_roi_overlap=float(np.min(overlaps)) if overlaps else 0.0,
        total_evaluations=int(eval_count),
        opt_ms=float(opt_ms),
        sequential_n_var_curve=seq_n_var_curve,
    )
