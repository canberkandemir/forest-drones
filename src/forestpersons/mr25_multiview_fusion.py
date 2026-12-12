"""MR-25: Geometric Multi-View Person Detection and Detection-Level Fusion.

Implements clean-room, CPU/MPS/CUDA-portable planar multi-view projection,
baseline-diversity independence weighting, geometric box association, and
detection-level fusion methods (Methods D–G) built directly on the verified
pinhole geometry of ``aos_visibility.py`` and ``aos_pose_correction.py``.

Important geometric scope note:
- Uses approximate planar Synthetic Focal Plane (SFP) projection ``H_{src->ref}``
  because full DEMs, 3D person annotations, and official virtual-camera metadata
  remain unavailable on the 17-flight AOS corpus.
- Explicitly distinguishes planar multi-view reference-coordinate localization
  from genuine 3D person detection, and models target height parallax uncertainty
  ``sigma_parallax(b, h, d)`` when combining detections across baselines.
- Enforces hard split-isolation guards blocking all protected AOS TEST scenes
  (``F0–F7, F9, F11``).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .aos_pose_correction import apply_local_pose_delta, perturb_extrinsics
from .aos_visibility import (
    FLIR_RECT_HEIGHT,
    FLIR_RECT_WIDTH,
    assert_non_test_scene,
    camera_center_from_m3x4,
    flir_rectified_intrinsics,
)
from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction, evaluate_sar_detection_suite


# ---------------------------------------------------------------------------
# 1. Exact Planar Ray-Plane Geometry & Box Projection (Consistent with PlanarAOSRenderer)
# ---------------------------------------------------------------------------


def sfp_plane_normal_ref(tilt_x_deg: float, tilt_y_deg: float) -> np.ndarray:
    """Unit normal of the Synthetic Focal Plane in reference camera coordinates."""

    ax = math.radians(float(tilt_x_deg))
    ay = math.radians(float(tilt_y_deg))
    return np.array(
        [math.sin(ay), -math.sin(ax) * math.cos(ay), math.cos(ax) * math.cos(ay)],
        dtype=np.float64,
    )


def compute_sfp_homography_ref_to_src(
    m_ref: np.ndarray,
    m_src: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
) -> np.ndarray:
    """Exact 3x3 homography ``H_{ref->src}`` induced by the focal plane ``(d, tx, ty)``.

    Matches ``PlanarAOSRenderer.render`` in ``aos_visibility.py`` to float64 precision:
    for any reference pixel ``u_ref``, ray intersection with ``n_ref . (p - [0,0,d]) = 0``
    reprojected into ``m_src`` equals ``H_{ref->src} @ [u_ref, 1]^T`` up to scale.
    """

    if distance_d <= 1e-4:
        raise ValueError(f"distance_d must be > 0, got {distance_d}")
    mr = np.asarray(m_ref, dtype=np.float64)
    ms = np.asarray(m_src, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    K_inv = np.linalg.inv(K)

    Rr, tr = mr[:, :3], mr[:, 3]
    Rs, ts = ms[:, :3], ms[:, 3]
    R_rel = Rs @ Rr.T
    t_rel = ts - R_rel @ tr

    n_ref = sfp_plane_normal_ref(tilt_x_deg, tilt_y_deg)
    d0 = float(n_ref[2] * float(distance_d))  # n_ref . [0, 0, d]
    if abs(d0) < 1e-8:
        raise ValueError("Degenerate focal plane parallel to optical axis.")

    # p_src = R_rel p_ref + t_rel = (R_rel + (t_rel n_ref^T) / d0) p_ref
    H_cam = R_rel + np.outer(t_rel, n_ref) / d0
    return K @ H_cam @ K_inv


def project_points_src_to_ref(
    pts_uv: np.ndarray,
    m_src: np.ndarray,
    m_ref: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 2D pixel points ``(M, 2)`` from source camera onto SFP and into reference camera.

    Performs explicit 3D ray-plane intersection with cheirality checks (``z_src > 0`` and
    ``z_ref > 0``) so points behind either camera or parallel to the focal plane are rejected.

    Returns:
        ``(ref_uv (M, 2), valid_mask (M,))``
    """

    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    M = pts.shape[0]
    if M == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)

    mr = np.asarray(m_ref, dtype=np.float64)
    ms = np.asarray(m_src, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    K_inv = np.linalg.inv(K)

    Rr, tr = mr[:, :3], mr[:, 3]
    Rs, ts = ms[:, :3], ms[:, 3]
    Cr = camera_center_from_m3x4(mr)
    Cs = camera_center_from_m3x4(ms)

    # Focal plane in world coordinates: n_w . (P_w - P0_w) = 0
    n_ref = sfp_plane_normal_ref(tilt_x_deg, tilt_y_deg)
    n_w = Rr.T @ n_ref
    p0_w = Cr + Rr.T @ np.array([0.0, 0.0, float(distance_d)], dtype=np.float64)

    # Rays from source camera in world coordinates: P_w(lambda) = Cs + lambda * d_w
    hom = np.concatenate([pts, np.ones((M, 1), dtype=np.float64)], axis=1)  # (M, 3)
    rays_src = hom @ K_inv.T  # (M, 3), z_src_unit == 1
    d_w = rays_src @ Rs  # (M, 3) because Rs^T @ r = (r^T @ Rs)^T

    denom = d_w @ n_w  # (M,)
    numer = float(np.dot(p0_w - Cs, n_w))
    valid = np.abs(denom) > 1e-8
    lam = np.zeros(M, dtype=np.float64)
    lam[valid] = numer / denom[valid]
    valid &= lam > 1e-4  # Must be strictly in front of source camera

    P_w = Cs[None, :] + lam[:, None] * d_w  # (M, 3)
    P_ref = P_w @ Rr.T + tr[None, :]  # (M, 3)
    valid &= P_ref[:, 2] > 1e-4  # Must be strictly in front of reference camera

    proj = np.full((M, 2), np.nan, dtype=np.float64)
    if np.any(valid):
        uvw = P_ref[valid] @ K.T
        proj[valid, 0] = uvw[:, 0] / uvw[:, 2]
        proj[valid, 1] = uvw[:, 1] / uvw[:, 2]
    return proj, valid


def local_homography_scale(
    center_uv: tuple[float, float],
    m_src: np.ndarray,
    m_ref: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    eps_px: float = 2.0,
) -> tuple[float, float, bool]:
    """Estimate local anisotropic `(scale_x, scale_y)` at `center_uv` via finite differences."""

    cx, cy = float(center_uv[0]), float(center_uv[1])
    probe = np.array(
        [[cx - eps_px, cy], [cx + eps_px, cy], [cx, cy - eps_px], [cx, cy + eps_px]],
        dtype=np.float64,
    )
    out, valid = project_points_src_to_ref(
        probe, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg
    )
    if not bool(np.all(valid)):
        return 1.0, 1.0, False
    dx_vec = (out[1] - out[0]) / (2.0 * eps_px)
    dy_vec = (out[3] - out[2]) / (2.0 * eps_px)
    sx = float(np.linalg.norm(dx_vec))
    sy = float(np.linalg.norm(dy_vec))
    return sx, sy, True


def estimate_height_parallax_px(
    baseline_m: float,
    focal_px: float,
    distance_d: float,
    assumed_height_m: float = 1.0,
) -> float:
    """Approximate pixel parallax shift for an off-plane person of height ``assumed_height_m``."""

    if distance_d <= 1e-4:
        return 0.0
    return float(focal_px * abs(baseline_m) * assumed_height_m / (distance_d * distance_d))


def check_point_visible_in_view(
    pt_ref_uv: tuple[float, float],
    m_ref: np.ndarray,
    m_src: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    width: int = FLIR_RECT_WIDTH,
    height: int = FLIR_RECT_HEIGHT,
    margin_px: float = 4.0,
) -> bool:
    """Return True if the focal-plane point at ``pt_ref_uv`` projects inside ``m_src``'s FoV."""

    proj, valid = project_points_src_to_ref(
        np.array([[float(pt_ref_uv[0]), float(pt_ref_uv[1])]], dtype=np.float64),
        m_src=m_ref,
        m_ref=m_src,
        K=K,
        distance_d=distance_d,
        tilt_x_deg=tilt_x_deg,
        tilt_y_deg=tilt_y_deg,
    )
    if not bool(valid[0]):
        return False
    u, v = float(proj[0, 0]), float(proj[0, 1])
    return (margin_px <= u <= float(width) - margin_px) and (margin_px <= v <= float(height) - margin_px)


@dataclass
class ProjectedDetection:
    """Single source-view detection projected into the reference camera coordinate frame."""

    box_ref: tuple[float, float, float, float]
    confidence: float
    view_index: int
    is_ref_view: bool
    baseline_dist: float
    parallax_sigma_px: float
    fov_weight: float
    src_box: tuple[float, float, float, float]
    projection_mode: str


def project_box_src_to_ref(
    box_src: Sequence[float],
    m_src: np.ndarray,
    m_ref: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    width: int = FLIR_RECT_WIDTH,
    height: int = FLIR_RECT_HEIGHT,
    mode: str = "corners",
    min_box_side_px: float = 3.0,
    max_box_area_frac: float = 0.45,
) -> tuple[tuple[float, float, float, float] | None, float]:
    """Project a single source bounding box ``[x1, y1, x2, y2]`` into reference coordinates.

    Modes:
    - ``"corners"``: project 4 corners + 4 edge midpoints via exact ray-plane intersection
      and form the clipped axis-aligned bounding box.
    - ``"center_scale"``: project box center and scale width/height by local projective
      Jacobian (mitigates corner shear when a standing person extends off the focal plane).

    Returns ``(box_ref_xyxy_or_None, fov_weight in [0, 1])``.
    """

    x1, y1, x2, y2 = [float(v) for v in box_src]
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None, 0.0

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    if mode == "corners":
        pts = np.array(
            [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2],
                [cx, y1],
                [cx, y2],
                [x1, cy],
                [x2, cy],
            ],
            dtype=np.float64,
        )
        proj, valid = project_points_src_to_ref(
            pts, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg
        )
        if int(valid.sum()) < 4:
            return None, 0.0
        vp = proj[valid]
        rx1, ry1 = float(vp[:, 0].min()), float(vp[:, 1].min())
        rx2, ry2 = float(vp[:, 0].max()), float(vp[:, 1].max())
    elif mode == "center_scale":
        c_proj, c_valid = project_points_src_to_ref(
            np.array([[cx, cy]], dtype=np.float64),
            m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg,
        )
        if not bool(c_valid[0]):
            return None, 0.0
        sx, sy, ok = local_homography_scale(
            (cx, cy), m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg
        )
        if not ok:
            return None, 0.0
        # Clamp extreme perspective jacobians for numerical stability
        sx = float(np.clip(sx, 0.25, 4.0))
        sy = float(np.clip(sy, 0.25, 4.0))
        rcx, rcy = float(c_proj[0, 0]), float(c_proj[0, 1])
        rx1 = rcx - 0.5 * bw * sx
        ry1 = rcy - 0.5 * bh * sy
        rx2 = rcx + 0.5 * bw * sx
        ry2 = rcy + 0.5 * bh * sy
    else:
        raise ValueError(f"Unsupported projection mode: {mode!r}")

    unclipped_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    if unclipped_area <= 1e-6:
        return None, 0.0

    cx1 = max(0.0, min(float(width), rx1))
    cy1 = max(0.0, min(float(height), ry1))
    cx2 = max(0.0, min(float(width), rx2))
    cy2 = max(0.0, min(float(height), ry2))
    cw = cx2 - cx1
    ch = cy2 - cy1
    if cw < min_box_side_px or ch < min_box_side_px:
        return None, 0.0
    clipped_area = cw * ch
    if clipped_area / float(width * height) > max_box_area_frac:
        return None, 0.0

    # FoV weight reflects fraction inside image frame and smooth border attenuation
    in_frame_frac = float(np.clip(clipped_area / unclipped_area, 0.0, 1.0))
    border_dist = min(0.5 * (cx1 + cx2), float(width) - 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2), float(height) - 0.5 * (cy1 + cy2))
    border_w = float(np.clip(border_dist / 16.0, 0.25, 1.0))
    return (cx1, cy1, cx2, cy2), float(in_frame_frac * border_w)


# ---------------------------------------------------------------------------
# 2. Baseline-Diversity & Distinct-View Independence Weighting
# ---------------------------------------------------------------------------


def compute_view_independence_weights(
    centers_subset: np.ndarray,
    *,
    length_scale: float = 0.65,
) -> tuple[np.ndarray, float, int]:
    """Compute per-view independence weights preventing correlated neighboring views from double-counting.

    Uses a radial Gaussian similarity kernel ``K_ij = exp(-||C_i - C_j||^2 / (2 * l^2))``:
    - Each view receives weight ``w_i = 1 / sum_j K_ij`` so ``K`` coincident cameras share
      total weight ``1.0`` instead of ``K``.
    - ``n_effective = sum_i w_i`` lies smoothly in ``[1, M]``.
    - ``n_distinct_bins`` counts greedy baseline-separated views separated by at least
      ``length_scale`` in camera-center XY space.
    """

    pts = np.asarray(centers_subset, dtype=np.float64).reshape(-1, 3)
    m = pts.shape[0]
    if m == 0:
        return np.zeros((0,), dtype=np.float64), 0.0, 0
    if m == 1 or length_scale <= 1e-8:
        return np.ones((m,), dtype=np.float64), float(m), int(m)

    diff = pts[:, None, :2] - pts[None, :, :2]
    d2 = np.sum(diff * diff, axis=-1)
    sim = np.exp(-d2 / (2.0 * float(length_scale) ** 2))
    weights = 1.0 / np.maximum(np.sum(sim, axis=1), 1.0)
    n_eff = float(np.sum(weights))

    # Greedy distinct baseline bins (order-invariant: sort by XY coordinate first)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    chosen: list[np.ndarray] = []
    for idx in order:
        p = pts[idx, :2]
        if all(float(np.linalg.norm(p - c)) >= float(length_scale) for c in chosen):
            chosen.append(p)
    return weights, n_eff, len(chosen)


# ---------------------------------------------------------------------------
# 3. Project All Source-View Detections into Reference Frame
# ---------------------------------------------------------------------------


def project_multiview_detections(
    per_view_preds: dict[int, list[EvaluationPrediction]],
    view_indices: Sequence[int],
    extrinsics_m3x4: np.ndarray,
    ref_index: int,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    projection_mode: str = "corners",
    source_conf_floor: float = 0.01,
    assumed_height_m: float = 1.0,
    width: int = FLIR_RECT_WIDTH,
    height: int = FLIR_RECT_HEIGHT,
) -> list[ProjectedDetection]:
    """Project independent detections from ``view_indices`` into reference camera ``ref_index``."""

    m_ref = np.asarray(extrinsics_m3x4[ref_index], dtype=np.float64)
    c_ref = camera_center_from_m3x4(m_ref)
    focal_px = float(K[0, 0])
    out: list[ProjectedDetection] = []

    for vidx in view_indices:
        v = int(vidx)
        preds = [p for p in per_view_preds.get(v, []) if float(p.confidence) >= source_conf_floor]
        if not preds:
            continue
        m_src = np.asarray(extrinsics_m3x4[v], dtype=np.float64)
        c_src = camera_center_from_m3x4(m_src)
        b_dist = float(np.linalg.norm(c_src[:2] - c_ref[:2]))
        p_sigma = estimate_height_parallax_px(b_dist, focal_px, distance_d, assumed_height_m)
        is_ref = (v == int(ref_index))
        if is_ref:
            for pred in preds:
                box_ref = (
                    max(0.0, min(float(width), float(pred.box[0]))),
                    max(0.0, min(float(height), float(pred.box[1]))),
                    max(0.0, min(float(width), float(pred.box[2]))),
                    max(0.0, min(float(height), float(pred.box[3]))),
                )
                if box_ref[2] - box_ref[0] < 2.0 or box_ref[3] - box_ref[1] < 2.0:
                    continue
                out.append(
                    ProjectedDetection(
                        box_ref=box_ref,
                        confidence=float(pred.confidence),
                        view_index=v,
                        is_ref_view=True,
                        baseline_dist=b_dist,
                        parallax_sigma_px=p_sigma,
                        fov_weight=1.0,
                        src_box=tuple(float(x) for x in pred.box),
                        projection_mode=projection_mode,
                    )
                )
            continue

        # Batch-project all detections from view v in ONE vectorized ray-plane pass
        valid_preds = [p for p in preds if (float(p.box[2]) > float(p.box[0]) and float(p.box[3]) > float(p.box[1]))]
        if not valid_preds:
            continue
        b_arr = np.array([[float(x) for x in p.box] for p in valid_preds], dtype=np.float64)
        k_n = b_arr.shape[0]
        x1, y1, x2, y2 = b_arr[:, 0], b_arr[:, 1], b_arr[:, 2], b_arr[:, 3]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = x2 - x1, y2 - y1

        if projection_mode == "corners":
            pts = np.stack(
                [
                    np.stack([x1, y1], axis=1),
                    np.stack([x2, y1], axis=1),
                    np.stack([x2, y2], axis=1),
                    np.stack([x1, y2], axis=1),
                    np.stack([cx, y1], axis=1),
                    np.stack([cx, y2], axis=1),
                    np.stack([x1, cy], axis=1),
                    np.stack([x2, cy], axis=1),
                ],
                axis=1,
            ).reshape(-1, 2)
            proj_all, val_all = project_points_src_to_ref(
                pts, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg
            )
            proj_all = proj_all.reshape(k_n, 8, 2)
            val_all = val_all.reshape(k_n, 8)
            for idx_p, pred in enumerate(valid_preds):
                vm = val_all[idx_p]
                if int(vm.sum()) < 4:
                    continue
                vp = proj_all[idx_p, vm]
                rx1, ry1 = float(vp[:, 0].min()), float(vp[:, 1].min())
                rx2, ry2 = float(vp[:, 0].max()), float(vp[:, 1].max())
                unclipped_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
                if unclipped_area <= 1e-6:
                    continue
                cx1, cy1 = max(0.0, min(float(width), rx1)), max(0.0, min(float(height), ry1))
                cx2, cy2 = max(0.0, min(float(width), rx2)), max(0.0, min(float(height), ry2))
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw < 3.0 or ch < 3.0 or (cw * ch) / float(width * height) > 0.45:
                    continue
                in_frame_frac = float(np.clip((cw * ch) / unclipped_area, 0.0, 1.0))
                bdist = min(0.5 * (cx1 + cx2), float(width) - 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2), float(height) - 0.5 * (cy1 + cy2))
                fov_w = float(in_frame_frac * np.clip(bdist / 16.0, 0.25, 1.0))
                out.append(
                    ProjectedDetection(
                        box_ref=(cx1, cy1, cx2, cy2),
                        confidence=float(pred.confidence),
                        view_index=v,
                        is_ref_view=False,
                        baseline_dist=b_dist,
                        parallax_sigma_px=p_sigma,
                        fov_weight=fov_w,
                        src_box=tuple(float(x) for x in pred.box),
                        projection_mode=projection_mode,
                    )
                )
        elif projection_mode == "center_scale":
            eps = 2.0
            pts = np.stack(
                [
                    np.stack([cx, cy], axis=1),
                    np.stack([cx - eps, cy], axis=1),
                    np.stack([cx + eps, cy], axis=1),
                    np.stack([cx, cy - eps], axis=1),
                    np.stack([cx, cy + eps], axis=1),
                ],
                axis=1,
            ).reshape(-1, 2)
            proj_all, val_all = project_points_src_to_ref(
                pts, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg
            )
            proj_all = proj_all.reshape(k_n, 5, 2)
            val_all = val_all.reshape(k_n, 5)
            for idx_p, pred in enumerate(valid_preds):
                if not bool(np.all(val_all[idx_p])):
                    continue
                rcx, rcy = float(proj_all[idx_p, 0, 0]), float(proj_all[idx_p, 0, 1])
                sx = float(np.clip(np.linalg.norm((proj_all[idx_p, 2] - proj_all[idx_p, 1]) / (2.0 * eps)), 0.25, 4.0))
                sy = float(np.clip(np.linalg.norm((proj_all[idx_p, 4] - proj_all[idx_p, 3]) / (2.0 * eps)), 0.25, 4.0))
                rx1, ry1 = rcx - 0.5 * float(bw[idx_p]) * sx, rcy - 0.5 * float(bh[idx_p]) * sy
                rx2, ry2 = rcx + 0.5 * float(bw[idx_p]) * sx, rcy + 0.5 * float(bh[idx_p]) * sy
                unclipped_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
                if unclipped_area <= 1e-6:
                    continue
                cx1, cy1 = max(0.0, min(float(width), rx1)), max(0.0, min(float(height), ry1))
                cx2, cy2 = max(0.0, min(float(width), rx2)), max(0.0, min(float(height), ry2))
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw < 3.0 or ch < 3.0 or (cw * ch) / float(width * height) > 0.45:
                    continue
                in_frame_frac = float(np.clip((cw * ch) / unclipped_area, 0.0, 1.0))
                bdist = min(0.5 * (cx1 + cx2), float(width) - 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2), float(height) - 0.5 * (cy1 + cy2))
                fov_w = float(in_frame_frac * np.clip(bdist / 16.0, 0.25, 1.0))
                out.append(
                    ProjectedDetection(
                        box_ref=(cx1, cy1, cx2, cy2),
                        confidence=float(pred.confidence),
                        view_index=v,
                        is_ref_view=False,
                        baseline_dist=b_dist,
                        parallax_sigma_px=p_sigma,
                        fov_weight=fov_w,
                        src_box=tuple(float(x) for x in pred.box),
                        projection_mode=projection_mode,
                    )
                )
        else:
            raise ValueError(f"Unsupported projection mode: {projection_mode!r}")
    return out


# ---------------------------------------------------------------------------
# 4. Geometric Detection Fusion Methods (D, E, F, G)
# ---------------------------------------------------------------------------


def _cluster_projected_detections(
    projected: list[ProjectedDetection],
    *,
    iou_threshold: float = 0.25,
    center_dist_px: float | None = None,
) -> list[list[ProjectedDetection]]:
    """Greedy confidence-ordered geometric association clustering across views.

    Prevents multiple detections from the same view inside a single cluster from
    inflating distinct-view support (only the highest-scoring detection per view
    is retained per cluster, eliminating within-view duplicates cleanly).
    """

    if not projected:
        return []
    ordered = sorted(projected, key=lambda d: d.confidence, reverse=True)
    n_ord = len(ordered)
    rep_boxes = np.empty((n_ord, 4), dtype=np.float64)
    rep_ctrs = np.empty((n_ord, 2), dtype=np.float64)
    rep_areas = np.empty((n_ord,), dtype=np.float64)
    rep_wsum = np.empty((n_ord,), dtype=np.float64)
    rep_wb = np.empty((n_ord, 4), dtype=np.float64)
    clusters: list[list[ProjectedDetection]] = []
    cluster_views: list[set[int]] = []
    n_c = 0

    for det in ordered:
        dx1, dy1, dx2, dy2 = det.box_ref
        dcx = 0.5 * (dx1 + dx2)
        dcy = 0.5 * (dy1 + dy2)
        d_area = max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1)
        best_c = -1
        if n_c > 0:
            rb = rep_boxes[:n_c]
            ix1 = np.maximum(rb[:, 0], dx1)
            iy1 = np.maximum(rb[:, 1], dy1)
            ix2 = np.minimum(rb[:, 2], dx2)
            iy2 = np.minimum(rb[:, 3], dy2)
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = rep_areas[:n_c] + d_area - inter
            ious = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
            matched = ious >= iou_threshold
            sims = ious.copy()
            if center_dist_px is not None:
                rc = rep_ctrs[:n_c]
                cdist = np.hypot(dcx - rc[:, 0], dcy - rc[:, 1])
                c_match = (~matched) & (cdist <= center_dist_px)
                if np.any(c_match):
                    matched = matched | c_match
                    sims = np.where(c_match, 1e-3 + (1.0 - cdist / max(center_dist_px, 1e-6)) * 0.24, sims)
            if np.any(matched):
                sims_masked = np.where(matched, sims, -1.0)
                best_c = int(np.argmax(sims_masked))

        if best_c >= 0:
            # Keep at most 1 detection per view_index in each cluster (suppresses per-view duplicates)
            if det.view_index not in cluster_views[best_c]:
                clusters[best_c].append(det)
                cluster_views[best_c].add(det.view_index)
                w = float(det.confidence)
                rep_wsum[best_c] += w
                rep_wb[best_c, 0] += w * dx1
                rep_wb[best_c, 1] += w * dy1
                rep_wb[best_c, 2] += w * dx2
                rep_wb[best_c, 3] += w * dy2
                wden = max(float(rep_wsum[best_c]), 1e-8)
                avg = rep_wb[best_c] / wden
                rep_boxes[best_c] = avg
                rep_ctrs[best_c, 0] = 0.5 * (avg[0] + avg[2])
                rep_ctrs[best_c, 1] = 0.5 * (avg[1] + avg[3])
                rep_areas[best_c] = max(0.0, avg[2] - avg[0]) * max(0.0, avg[3] - avg[1])
        else:
            clusters.append([det])
            cluster_views.append({det.view_index})
            w = float(det.confidence)
            rep_boxes[n_c] = (dx1, dy1, dx2, dy2)
            rep_ctrs[n_c] = (dcx, dcy)
            rep_areas[n_c] = d_area
            rep_wsum[n_c] = w
            rep_wb[n_c] = (w * dx1, w * dy1, w * dx2, w * dy2)
            n_c += 1
    return clusters


def fuse_projected_detections(
    projected: list[ProjectedDetection],
    *,
    image_id: str,
    method: str,
    all_view_indices: Sequence[int],
    extrinsics_m3x4: np.ndarray,
    ref_index: int,
    K: np.ndarray,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    assoc_iou: float = 0.25,
    center_dist_px: float | None = 18.0,
    baseline_length_scale: float = 0.65,
    min_distinct_views: int = 2,
    single_view_rescue_conf: float | None = None,
    parallax_sigma_scale: float = 14.0,
    max_det: int = 100,
) -> tuple[list[EvaluationPrediction], dict[str, Any]]:
    """Fuse projected multi-view detections into reference-frame ``EvaluationPrediction`` list.

    Supported methods:
    - ``"D_proj_nms"``: Project all source-view boxes + greedy NMS (keeps highest-confidence box).
    - ``"E_proj_wbf"``: Geometrically projected Weighted Boxes Fusion normalized by effective
      aperture diversity (suppresses single-view noise while preserving consensus boxes).
    - ``"F_mv_consensus"``: Multi-view distinct-baseline consensus (``n_distinct >= min_distinct_views``)
      with optional high-confidence single-view rescue (``single_view_rescue_conf``) so heavily
      occluded people visible through a single foliage gap are not automatically discarded.
    - ``"G_vis_geom_fusion"``: Visibility-aware and geometry-uncertainty-aware fusion weighting
      each detection by FoV visibility, height-parallax uncertainty, and baseline independence,
      scoring clusters with single-view peak preservation + log-odds multi-view corroboration
      normalized by the number of views where the projected location was actually inside FoV.
    """

    if not projected:
        return [], {"n_projected": 0, "n_clusters": 0, "n_fused": 0, "single_view_rescued": 0}

    centers_all = np.stack([camera_center_from_m3x4(extrinsics_m3x4[int(v)]) for v in all_view_indices], axis=0)
    _, n_eff_total, n_dist_total = compute_view_independence_weights(centers_all, length_scale=baseline_length_scale)
    n_eff_total = max(n_eff_total, 1.0)

    if method == "D_proj_nms":
        ordered = sorted(projected, key=lambda d: d.confidence, reverse=True)
        kept: list[ProjectedDetection] = []
        for det in ordered:
            if all(box_iou(k.box_ref, det.box_ref) < assoc_iou for k in kept):
                kept.append(det)
                if len(kept) >= max_det:
                    break
        preds = [EvaluationPrediction(image_id=image_id, box=list(k.box_ref), confidence=float(k.confidence)) for k in kept]
        return preds, {"n_projected": len(projected), "n_clusters": len(kept), "n_fused": len(preds), "single_view_rescued": 0}

    clusters = _cluster_projected_detections(projected, iou_threshold=assoc_iou, center_dist_px=center_dist_px)
    fused: list[EvaluationPrediction] = []
    rescued = 0
    cluster_supports: list[int] = []
    cluster_spreads: list[float] = []

    # Precompute camera centers for all views once (avoids repeated matrix ops per cluster)
    all_v_ints = [int(v) for v in all_view_indices]
    center_cache: dict[int, np.ndarray] = {v: camera_center_from_m3x4(extrinsics_m3x4[v]) for v in all_v_ints}

    # For Method G, precompute visibility of every cluster center across all views in ONE vectorized pass per view!
    g_fboxes: list[np.ndarray] = []
    g_vis_neff: list[float] = []
    if method == "G_vis_geom_fusion" and clusters:
        n_cl = len(clusters)
        cl_ctrs = np.empty((n_cl, 2), dtype=np.float64)
        for ci, cl in enumerate(clusters):
            c_centers = np.stack([center_cache.get(d.view_index, camera_center_from_m3x4(extrinsics_m3x4[d.view_index])) for d in cl], axis=0)
            indep_w, _, _ = compute_view_independence_weights(c_centers, length_scale=baseline_length_scale)
            boxes = np.array([d.box_ref for d in cl], dtype=np.float64)
            confs = np.array([d.confidence for d in cl], dtype=np.float64)
            parallax_w = np.array([math.exp(-0.5 * (d.parallax_sigma_px / max(parallax_sigma_scale, 1.0)) ** 2) for d in cl], dtype=np.float64)
            fov_w = np.array([d.fov_weight for d in cl], dtype=np.float64)
            ref_boost = np.array([1.25 if d.is_ref_view else 1.0 for d in cl], dtype=np.float64)
            geom_w = confs * indep_w * parallax_w * fov_w * ref_boost
            fbox = (geom_w[:, None] * boxes).sum(axis=0) / max(float(geom_w.sum()), 1e-8)
            g_fboxes.append(fbox)
            cl_ctrs[ci, 0] = 0.5 * (fbox[0] + fbox[2])
            cl_ctrs[ci, 1] = 0.5 * (fbox[1] + fbox[3])
        m_ref = np.asarray(extrinsics_m3x4[ref_index], dtype=np.float64)
        vis_mat = np.zeros((n_cl, len(all_v_ints)), dtype=bool)
        for j, vi in enumerate(all_v_ints):
            if vi == int(ref_index):
                vis_mat[:, j] = True
            else:
                pr, va = project_points_src_to_ref(
                    cl_ctrs, m_src=m_ref, m_ref=extrinsics_m3x4[vi], K=K,
                    distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg,
                )
                vis_mat[:, j] = (
                    va
                    & (pr[:, 0] >= 4.0)
                    & (pr[:, 0] <= float(FLIR_RECT_WIDTH) - 4.0)
                    & (pr[:, 1] >= 4.0)
                    & (pr[:, 1] <= float(FLIR_RECT_HEIGHT) - 4.0)
                )
        # Precompute pairwise similarity matrix across all_v_ints ONCE so n_eff_vis per cluster is O(N^2) masking!
        all_pts = np.stack([center_cache[v] for v in all_v_ints], axis=0)[:, :2]
        d2_all = np.sum((all_pts[:, None, :] - all_pts[None, :, :]) ** 2, axis=-1)
        sim_all = np.exp(-d2_all / (2.0 * max(float(baseline_length_scale), 1e-8) ** 2))
        for ci in range(n_cl):
            vm = vis_mat[ci]
            if np.any(vm):
                sub = sim_all[np.ix_(vm, vm)]
                g_vis_neff.append(float(np.sum(1.0 / np.maximum(np.sum(sub, axis=1), 1.0))))
            else:
                g_vis_neff.append(1.0)

    for ci, cl in enumerate(clusters):
        c_views = [d.view_index for d in cl]
        c_centers = np.stack([center_cache.get(v, camera_center_from_m3x4(extrinsics_m3x4[v])) for v in c_views], axis=0)
        indep_w, n_eff_c, n_dist_c = compute_view_independence_weights(c_centers, length_scale=baseline_length_scale)
        cluster_supports.append(n_dist_c)

        boxes = np.array([d.box_ref for d in cl], dtype=np.float64)
        confs = np.array([d.confidence for d in cl], dtype=np.float64)
        ctrs = np.stack([0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])], axis=1)
        spread_px = float(np.mean(np.linalg.norm(ctrs - ctrs.mean(axis=0, keepdims=True), axis=1))) if len(cl) > 1 else 0.0
        cluster_spreads.append(spread_px)

        if method == "E_proj_wbf":
            # Weighted Boxes Fusion weighted by confidence * baseline independence
            w = confs * indep_w
            wsum = max(float(w.sum()), 1e-8)
            fbox = (w[:, None] * boxes).sum(axis=0) / wsum
            # Classic WBF score scaled smoothly by effective independent view support
            mean_c = float(np.sum(confs * indep_w) / max(float(indep_w.sum()), 1e-8))
            # Soft saturation denominator so large N doesn't crush valid partial-visibility targets
            denom = min(n_eff_total, max(3.0, 0.5 * n_eff_total))
            support_factor = min(1.0, n_eff_c / denom)
            score = float(np.clip(mean_c * (0.35 + 0.65 * support_factor), 0.0, 1.0))
            fused.append(EvaluationPrediction(image_id=image_id, box=[float(v) for v in fbox], confidence=score))

        elif method == "F_mv_consensus":
            max_conf = float(confs.max())
            ref_confs = [d.confidence for d in cl if d.is_ref_view]
            max_ref_conf = max(ref_confs) if ref_confs else 0.0
            passes_consensus = n_dist_c >= int(min_distinct_views)
            passes_rescue = (
                single_view_rescue_conf is not None
                and (max_ref_conf >= float(single_view_rescue_conf) or max_conf >= float(single_view_rescue_conf))
            )
            if not (passes_consensus or passes_rescue):
                continue
            if not passes_consensus and passes_rescue:
                rescued += 1
            w = confs * indep_w
            wsum = max(float(w.sum()), 1e-8)
            fbox = (w[:, None] * boxes).sum(axis=0) / wsum
            # Consensus score combines top-k confidence with distinct-view support ratio
            top2 = float(np.mean(np.sort(confs)[-min(2, len(confs)):]))
            if passes_consensus:
                supp_bonus = min(1.0, (n_eff_c - 1.0) / max(min(n_eff_total, 5.0) - 1.0, 1.0))
                score = float(np.clip(0.55 * top2 + 0.45 * top2 * (0.5 + 0.5 * supp_bonus), 0.0, 1.0))
            else:
                # Rescued single-view detection retains calibrated slight discount vs corroborated target
                score = float(np.clip(0.92 * max_conf, 0.0, 1.0))
            fused.append(EvaluationPrediction(image_id=image_id, box=[float(v) for v in fbox], confidence=score))

        elif method == "G_vis_geom_fusion":
            parallax_w = np.array(
                [math.exp(-0.5 * (d.parallax_sigma_px / max(parallax_sigma_scale, 1.0)) ** 2) for d in cl],
                dtype=np.float64,
            )
            fbox = g_fboxes[ci]
            n_eff_vis = max(g_vis_neff[ci], n_eff_c, 1.0)

            # Visibility-normalized independent support + geometric-consistency factor + single-gap peak protection
            vis_support_frac = float(np.clip(n_eff_c / min(n_eff_vis, max(4.0, 0.55 * n_eff_vis)), 0.0, 1.0))
            spread_factor = math.exp(-0.5 * (spread_px / max(parallax_sigma_scale, 1.0)) ** 2)
            # Weighted evidence: preserves a strong reference/single-gap peak while strongly rewarding multi-view agreement
            w_mean_conf = float(np.sum(confs * indep_w * parallax_w) / max(float(np.sum(indep_w * parallax_w)), 1e-8))
            peak_conf = float(np.max(confs * np.sqrt(parallax_w)))
            if n_dist_c >= 2:
                # Corroborated detection: noisy-OR / evidence boost capped at 1.0
                corrob = 1.0 - math.prod(1.0 - float(np.clip(c * 0.72 * pw, 0.0, 0.98)) for c, pw in zip(confs, indep_w * parallax_w))
                score = float(np.clip(0.55 * corrob * (0.75 + 0.25 * spread_factor) + 0.45 * w_mean_conf * (0.5 + 0.5 * vis_support_frac), 0.0, 1.0))
            else:
                # Single-view detection: damped unless high confidence (soft rescue without hard cliff)
                if single_view_rescue_conf is not None and peak_conf >= float(single_view_rescue_conf):
                    rescued += 1
                    score = float(np.clip(0.85 * peak_conf, 0.0, 1.0))
                else:
                    score = float(np.clip(0.55 * peak_conf * (0.5 + 0.5 * vis_support_frac), 0.0, 1.0))
            fused.append(EvaluationPrediction(image_id=image_id, box=[float(v) for v in fbox], confidence=score))
        else:
            raise ValueError(f"Unknown MR-25 fusion method: {method!r}")

    fused.sort(key=lambda p: p.confidence, reverse=True)
    fused = fused[:max_det]
    return fused, {
        "n_projected": int(len(projected)),
        "n_clusters": int(len(clusters)),
        "n_fused": int(len(fused)),
        "single_view_rescued": int(rescued),
        "mean_distinct_support": round(float(np.mean(cluster_supports)), 3) if cluster_supports else 0.0,
        "mean_cluster_spread_px": round(float(np.mean(cluster_spreads)), 3) if cluster_spreads else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Controlled Synthetic Geometric Multi-View Validation Suite (Section 4)
# ---------------------------------------------------------------------------


def run_synthetic_multiview_geometry_suite(
    *,
    seeds: Sequence[int] = (20261212, 20261213),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Controlled geometric tests with known 3D poses, targets, occlusion, and error injection.

    Tests:
    - Accurate poses vs. controlled translation, rotation, and combined pose errors.
    - On-plane (h=0 m) vs. off-plane target height mismatch (h=1.5 m).
    - Partial multi-view visibility, missing detections, background FPs, duplicates,
      and a single-view-only heavily occluded person (visible in only 1 non-reference view).
    - Corners vs. center_scale box projection accuracy.
    - Methods A (single ref), D (proj NMS), E (proj WBF), F_strict (consensus no rescue),
      F_rescue (consensus + single-view rescue), and G (visibility+geometry fusion).
    """

    K = flir_rectified_intrinsics(512, 512, 0.95)
    d_true = 12.0
    tx_true, ty_true = 3.0, -2.5
    n_ref_ref = sfp_plane_normal_ref(tx_true, ty_true)

    # Build a 4x4 calibrated camera grid (16 views, span 6.0 m -> baseline up to ~4.2 m)
    xs = np.linspace(-3.0, 3.0, 4)
    ys = np.linspace(-3.0, 3.0, 4)
    true_Ms: list[np.ndarray] = []
    for yy in ys:
        for xx in xs:
            R = np.eye(3, dtype=np.float64)
            C = np.array([xx, yy, 0.0], dtype=np.float64)
            M = np.zeros((3, 4), dtype=np.float64)
            M[:, :3] = R
            M[:, 3] = -R @ C
            true_Ms.append(M)
    true_Ms_arr = np.stack(true_Ms, axis=0)
    ref_idx = 5  # Interior camera near center
    view_indices = list(range(len(true_Ms_arr)))

    # Helper: exact 3D point projection into camera M
    def _proj3d(P_w: np.ndarray, M: np.ndarray) -> tuple[float, float]:
        pc = M[:, :3] @ P_w + M[:, 3]
        uv = K @ pc
        return float(uv[0] / uv[2]), float(uv[1] / uv[2])

    # Place 6 ground-truth targets on/above the tilted SFP (1 is single-view-only heavily occluded!)
    # Express target positions in reference pixel coordinates (u, v), back-project onto SFP, then optionally lift by height h
    target_specs = [
        {"id": 1, "uv": (150.0, 170.0), "w": 24.0, "h": 34.0, "single_view_only": False},
        {"id": 2, "uv": (260.0, 190.0), "w": 22.0, "h": 30.0, "single_view_only": False},
        {"id": 3, "uv": (360.0, 220.0), "w": 26.0, "h": 36.0, "single_view_only": False},
        {"id": 4, "uv": (180.0, 330.0), "w": 20.0, "h": 28.0, "single_view_only": False},
        {"id": 5, "uv": (310.0, 340.0), "w": 24.0, "h": 32.0, "single_view_only": False},
        {"id": 6, "uv": (245.0, 275.0), "w": 22.0, "h": 30.0, "single_view_only": True},  # Visible ONLY in 1 non-ref view!
    ]

    regimes = [
        {"id": "accurate_h0", "txy": 0.0, "tz": 0.0, "rxy": 0.0, "rz": 0.0, "height_m": 0.0, "occ": 0.45},
        {"id": "accurate_h15_height_mismatch", "txy": 0.0, "tz": 0.0, "rxy": 0.0, "rz": 0.0, "height_m": 1.5, "occ": 0.45},
        {"id": "trans_err_025m", "txy": 0.25, "tz": 0.10, "rxy": 0.0, "rz": 0.0, "height_m": 0.0, "occ": 0.45},
        {"id": "rot_err_12deg", "txy": 0.0, "tz": 0.0, "rxy": 1.2, "rz": 1.2, "height_m": 0.0, "occ": 0.45},
        {"id": "combined_err_heavy_occ70", "txy": 0.22, "tz": 0.10, "rxy": 1.0, "rz": 1.0, "height_m": 1.0, "occ": 0.70},
    ]

    rows: list[dict[str, Any]] = []
    proj_diag_rows: list[dict[str, Any]] = []

    for reg in regimes:
        for seed in seeds:
            rng = np.random.default_rng(int(seed) + (zlib.crc32(reg["id"].encode("utf-8")) % 10000))
            # Perturbed poses used by the fusion pipeline (anchor frozen)
            if reg["txy"] > 0 or reg["rxy"] > 0 or reg["rz"] > 0:
                used_Ms, _ = perturb_extrinsics(
                    true_Ms_arr,
                    anchor_index=ref_idx,
                    trans_sigma_xy=reg["txy"],
                    trans_sigma_z=reg["tz"],
                    rot_sigma_xy_deg=reg["rxy"],
                    rot_sigma_z_deg=reg["rz"],
                    seed=int(seed) + 77,
                )
            else:
                used_Ms = true_Ms_arr.copy()

            # Compute exact 3D world centers of targets on SFP + optional height offset along -z (upward toward drone)
            Cr = camera_center_from_m3x4(true_Ms_arr[ref_idx])
            K_inv = np.linalg.inv(K)
            d0 = float(n_ref_ref[2] * d_true)
            gts_ref: list[EvaluationGroundTruth] = []
            target_world: list[dict[str, Any]] = []
            for ts in target_specs:
                u, v = ts["uv"]
                ray = K_inv @ np.array([u, v, 1.0])
                lam = d0 / float(np.dot(n_ref_ref, ray))
                P_plane = Cr + lam * ray
                P_3d = P_plane + np.array([0.0, 0.0, -float(reg["height_m"])])  # standing target closer to drone
                # True reference projection of the 3D target
                ru, rv = _proj3d(P_3d, true_Ms_arr[ref_idx])
                hw, hh = ts["w"] / 2.0, ts["h"] / 2.0
                gt_box = (ru - hw, rv - hh, ru + hw, rv + hh)
                gts_ref.append(EvaluationGroundTruth(annotation_id=ts["id"], image_id="syn_0", box=gt_box, visibility_level=20 if ts["single_view_only"] else 70))
                target_world.append({**ts, "P_3d": P_3d, "gt_box_ref": gt_box, "ref_uv": (ru, rv)})

            # Generate synthetic per-view independent detections with true camera projection + occlusion + FPs + duplicates
            per_view_preds: dict[int, list[EvaluationPrediction]] = {vi: [] for vi in view_indices}
            single_view_carrier = 6  # Non-reference neighbor camera that sees target #6 through a single canopy gap
            for vi in view_indices:
                M_true = true_Ms_arr[vi]
                for tw in target_world:
                    if tw["single_view_only"]:
                        if vi != single_view_carrier:
                            continue
                        conf = float(rng.uniform(0.84, 0.93))  # High-confidence single-gap detection
                    else:
                        # Reference view misses target #1 & #4 (occluded in reference!), other views see with prob (1 - occ)
                        if vi == ref_idx and tw["id"] in (1, 4):
                            continue
                        if vi != ref_idx and rng.random() < float(reg["occ"]):
                            continue
                        conf = float(rng.uniform(0.62, 0.92))
                    su, sv = _proj3d(tw["P_3d"], M_true)
                    if not (16.0 <= su <= 496.0 and 16.0 <= sv <= 496.0):
                        continue
                    # Realistic 1.5 px detector jitter
                    su += float(rng.normal(0.0, 1.5))
                    sv += float(rng.normal(0.0, 1.5))
                    hw, hh = tw["w"] / 2.0, tw["h"] / 2.0
                    sbox = [su - hw, sv - hh, su + hw, sv + hh]
                    per_view_preds[vi].append(EvaluationPrediction(image_id="syn_0", box=sbox, confidence=conf))
                    # Inject 20% within-view duplicate detection
                    if rng.random() < 0.20:
                        dbox = [sbox[0] + 3.0, sbox[1] - 2.0, sbox[2] + 3.0, sbox[3] - 2.0]
                        per_view_preds[vi].append(EvaluationPrediction(image_id="syn_0", box=dbox, confidence=conf * 0.78))

                # Inject 2 random background FPs per view (uncorrelated across views!)
                for _ in range(2):
                    bx = float(rng.uniform(30.0, 460.0))
                    by = float(rng.uniform(30.0, 460.0))
                    fconf = float(rng.uniform(0.45, 0.78))
                    per_view_preds[vi].append(EvaluationPrediction(image_id="syn_0", box=[bx, by, bx + 22.0, by + 28.0], confidence=fconf))

            # Measure exact projection error: corners vs center_scale on true targets
            for pmode in ("corners", "center_scale"):
                errs_px = []
                ious_proj = []
                for vi in view_indices:
                    if vi == ref_idx:
                        continue
                    for tw in target_world:
                        if tw["single_view_only"] and vi != single_view_carrier:
                            continue
                        su, sv = _proj3d(tw["P_3d"], true_Ms_arr[vi])
                        hw, hh = tw["w"] / 2.0, tw["h"] / 2.0
                        pbox, _ = project_box_src_to_ref(
                            [su - hw, sv - hh, su + hw, sv + hh],
                            used_Ms[vi], used_Ms[ref_idx], K,
                            distance_d=d_true, tilt_x_deg=tx_true, tilt_y_deg=ty_true, mode=pmode,
                        )
                        if pbox is not None:
                            pcx, pcy = 0.5 * (pbox[0] + pbox[2]), 0.5 * (pbox[1] + pbox[3])
                            errs_px.append(math.hypot(pcx - tw["ref_uv"][0], pcy - tw["ref_uv"][1]))
                            ious_proj.append(box_iou(tw["gt_box_ref"], pbox))
                proj_diag_rows.append({
                    "regime": reg["id"], "seed": int(seed), "proj_mode": pmode,
                    "mean_proj_err_px": round(float(np.mean(errs_px)), 3) if errs_px else float("nan"),
                    "p95_proj_err_px": round(float(np.percentile(errs_px, 95)), 3) if errs_px else float("nan"),
                    "mean_proj_iou": round(float(np.mean(ious_proj)), 4) if ious_proj else 0.0,
                })

            # Evaluate Methods A, D, E, F_strict, F_rescue, G using used_Ms (never using GT positions!)
            proj_all = project_multiview_detections(
                per_view_preds, view_indices, used_Ms, ref_idx, K,
                distance_d=d_true, tilt_x_deg=tx_true, tilt_y_deg=ty_true,
                projection_mode="center_scale", source_conf_floor=0.30,
            )
            method_specs = [
                ("A_single_ref", None, None),
                ("D_proj_nms", "D_proj_nms", None),
                ("E_proj_wbf", "E_proj_wbf", None),
                ("F_consensus_strict", "F_mv_consensus", None),
                ("F_consensus_rescue", "F_mv_consensus", 0.80),
                ("G_vis_geom_fusion", "G_vis_geom_fusion", 0.80),
            ]
            for mlabel, mcode, rescue_thr in method_specs:
                if mcode is None:
                    preds_out = per_view_preds[ref_idx]
                    meta = {"single_view_rescued": 0, "mean_cluster_spread_px": 0.0}
                else:
                    preds_out, meta = fuse_projected_detections(
                        proj_all, image_id="syn_0", method=mcode,
                        all_view_indices=view_indices, extrinsics_m3x4=used_Ms, ref_index=ref_idx, K=K,
                        distance_d=d_true, tilt_x_deg=tx_true, tilt_y_deg=ty_true,
                        assoc_iou=0.20, center_dist_px=24.0, baseline_length_scale=1.2,
                        min_distinct_views=2, single_view_rescue_conf=rescue_thr,
                    )
                sar = evaluate_sar_detection_suite(gts_ref, preds_out, ["syn_0"], confidence_threshold=0.55)
                op25 = sar["operating_by_iou"]["iou25"]
                op50 = sar["operating_by_iou"]["iou50"]
                # Did the single-view-only target (#6) survive at operating threshold 0.55?
                t6_box = target_world[-1]["gt_box_ref"]
                t6_hit = any(box_iou(t6_box, p.box) >= 0.25 for p in preds_out if p.confidence >= 0.55)
                rows.append({
                    "regime": reg["id"], "seed": int(seed), "method": mlabel,
                    "AP25": round(sar["ap_by_iou"]["AP25"], 4),
                    "AP50": round(sar["ap_by_iou"]["AP50"], 4),
                    "R25": round(op25["recall"], 4),
                    "FP25": int(op25["fp"]),
                    "R50": round(op50["recall"], 4),
                    "FP50": int(op50["fp"]),
                    "single_gap_target_survived": int(t6_hit),
                    "center_err25_px": round(op25["center_error_px_median"], 2) if not math.isnan(op25["center_error_px_median"]) else None,
                    "mean_spread_px": meta.get("mean_cluster_spread_px", 0.0),
                })

    # Aggregate synthetic summary across seeds
    summary_by_rm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        summary_by_rm.setdefault((r["regime"], r["method"]), []).append(r)
    agg_rows = []
    for (reg_id, mlabel), items in sorted(summary_by_rm.items()):
        agg_rows.append({
            "regime": reg_id, "method": mlabel,
            "AP25": round(float(np.mean([x["AP25"] for x in items])), 4),
            "AP50": round(float(np.mean([x["AP50"] for x in items])), 4),
            "R25": round(float(np.mean([x["R25"] for x in items])), 4),
            "FP25": round(float(np.mean([x["FP25"] for x in items])), 2),
            "R50": round(float(np.mean([x["R50"] for x in items])), 4),
            "FP50": round(float(np.mean([x["FP50"] for x in items])), 2),
            "single_gap_survival_rate": round(float(np.mean([x["single_gap_target_survived"] for x in items])), 2),
        })
    return agg_rows, {"raw_rows": rows, "projection_diagnostics": proj_diag_rows}
