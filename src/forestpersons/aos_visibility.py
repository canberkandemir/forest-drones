"""Portable planar Airborne Optical Sectioning (AOS) renderer and automatic visibility optimization.

Implements from first principles (MIT-clean PyTorch/NumPy/SciPy, compatible with CPU,
Apple MPS, and CUDA — zero OpenGL/Cython/non-commercial JKU-ICG code dependencies):

1. Exact pinhole ray-plane homography integration of calibrated multi-view thermal frames
   onto a 3D Synthetic Focal Plane (SFP) parameterized by distance ``d`` along the optical
   axis and tilt angles ``(tilt_x_deg, tilt_y_deg)``, matching the textbook projective
   geometry of Kurmi, Schedl & Bimber (IEEE GRSL 2020, DOI: 10.1109/LGRS.2020.2987471,
   arXiv:2005.04065) and exact FLIR rectified intrinsics (``fFactor=0.95``,
   ``fov=50.815436217896945 deg``) from ``RAW_lowresRGB/_rectification/src/undistort.cpp``.
2. Exact visibility / focus objectives:
   - Gray Level Variance (GLV): ``Var[X]`` over valid overlap mask (Kurmi et al. 2020).
   - Sample-normalized variance: ``N * Var[X]`` (Kurmi et al. 2021,
     DOI: 10.1109/LGRS.2021.3051718, arXiv:2012.08606) for comparing varying view counts ``N``.
   - Conventional focus baselines (Tenengrad Sobel gradient energy and Laplacian variance)
     for reproducing the paper's occlusion-invariance comparison.
3. Optimizers:
   - Bounded deterministic grid search over ``(d, tilt_x, tilt_y)``.
   - Local Sequential Quadratic Programming (``scipy.optimize.minimize(..., method="SLSQP")``),
     matching Kurmi et al. (2020) Table I.
4. Controlled synthetic occluded thermal light-field benchmark with known ground-truth
   focal plane ``(d_true, tx_true, ty_true)`` and Bernoulli foliage occluders ``D in [0, 1)``.
5. Strict split-isolation guards blocking any access to protected AOS ``TEST`` scenes
   (``F0–F7, F9, F11``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, optimize

FLIR_RECT_WIDTH = 512
FLIR_RECT_HEIGHT = 512
FLIR_RECT_FFACTOR = 0.95
FLIR_RECT_FOV_DEG = math.degrees(2.0 * math.atan(FLIR_RECT_FFACTOR / 2.0))  # 50.815436217896945

ALLOWED_NON_TEST_SPLITS = frozenset({"TRAIN", "VALID"})
PROTECTED_TEST_SCENES = frozenset({"F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F9", "F11"})
ALLOWED_TRAIN_VALID_SCENES = frozenset({"O1", "O2", "O3", "O4", "O5", "O6", "F8", "F10"})


def assert_non_test_scene(split: str, scene: str) -> None:
    """Hard split-isolation guard prohibiting protected TEST scenes in optimization."""

    if split.upper() not in ALLOWED_NON_TEST_SPLITS:
        raise ValueError(f"Protected split refused for MR-18B optimization: split={split!r}")
    if scene in PROTECTED_TEST_SCENES:
        raise ValueError(
            f"Protected TEST scene refused for MR-18B optimization: scene={scene!r} "
            f"(JKU-ICG F0 demo corresponds to protected TEST/F0)."
        )


def flir_rectified_intrinsics(
    width: int = FLIR_RECT_WIDTH,
    height: int = FLIR_RECT_HEIGHT,
    f_factor: float = FLIR_RECT_FFACTOR,
) -> np.ndarray:
    """Return exact 3x3 pinhole intrinsics ``K`` matching ``undistort.cpp``."""

    fx = float(width) / float(f_factor)
    fy = float(height) / float(f_factor)
    return np.array(
        [
            [fx, 0.0, float(width) / 2.0],
            [0.0, fy, float(height) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def camera_center_from_m3x4(m3x4: np.ndarray) -> np.ndarray:
    """Compute world camera center ``C = -R^T t`` from world-to-camera ``[R|t]``."""

    m = np.asarray(m3x4, dtype=np.float64)
    if m.shape != (3, 4):
        raise ValueError(f"Expected 3x4 extrinsics matrix, got {m.shape}")
    return -m[:, :3].T @ m[:, 3]


def select_aperture_views(
    centers: np.ndarray,
    ref_center: np.ndarray,
    *,
    aperture_radius: float | None,
    max_views: int,
    ref_index: int | None = None,
) -> np.ndarray:
    """Deterministically select up to ``max_views`` cameras within ``aperture_radius`` of ``ref_center``.

    Uses XY distance on the synthetic aperture plane, always retains ``ref_index`` if
    provided, and evenly subsamples eligible views in sequence order for uniform aperture
    coverage.
    """

    pts = np.asarray(centers, dtype=np.float64)
    ref = np.asarray(ref_center, dtype=np.float64)
    dists = np.linalg.norm(pts[:, :2] - ref[:2], axis=1)
    if aperture_radius is None or aperture_radius <= 0.0:
        eligible = np.arange(len(pts), dtype=np.int64)
    else:
        eligible = np.where(dists <= float(aperture_radius))[0]
        if len(eligible) < min(max_views, len(pts)):
            # Fall back to closest views so requested N is respected smoothly
            order = np.argsort(dists)
            eligible = np.sort(order[: min(max_views, len(pts))])
    if len(eligible) > max_views:
        pick = np.linspace(0, len(eligible) - 1, max_views, dtype=int)
        chosen = eligible[pick]
    else:
        chosen = eligible
    if ref_index is not None and ref_index not in chosen:
        chosen = np.unique(np.concatenate([chosen[:-1] if len(chosen) >= max_views else chosen, [ref_index]]))
    return np.asarray(chosen, dtype=np.int64)


def compute_focus_metrics(
    integral: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    n_views: int = 1,
    min_valid_frac: float = 0.25,
) -> dict[str, float]:
    """Compute Kurmi et al. (2020/2021) variance metrics and classical focus baselines.

    - ``glv``: Gray Level Variance ``Var[X]`` over ``valid_mask`` (Kurmi et al. 2020).
    - ``n_var``: Sample-normalized variance ``N * Var[X]`` (Kurmi et al. 2021).
    - ``tenengrad``: Mean squared Sobel gradient magnitude (conventional focus baseline).
    - ``laplacian_var``: Variance of discrete Laplacian (conventional focus baseline).
    """

    img = np.asarray(integral, dtype=np.float64)
    if valid_mask is None:
        mask = np.ones(img.shape, dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
    valid_frac = float(mask.mean())
    if int(mask.sum()) < 16 or valid_frac < min_valid_frac:
        return {"glv": 0.0, "n_var": 0.0, "tenengrad": 0.0, "laplacian_var": 0.0, "valid_frac": valid_frac}

    vals = img[mask]
    glv = float(np.var(vals))
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    # Erode border by 2 px so mask boundaries do not inject artificial derivative spikes
    inner = ndimage.binary_erosion(mask, iterations=2)
    if int(inner.sum()) < 16:
        inner = mask
    tenengrad = float(np.mean(gx[inner] ** 2 + gy[inner] ** 2))
    lap = ndimage.laplace(img)
    lap_var = float(np.var(lap[inner]))
    return {
        "glv": glv,
        "n_var": float(n_views) * glv,
        "tenengrad": tenengrad,
        "laplacian_var": lap_var,
        "valid_frac": valid_frac,
    }


def normalize_integral_to_uint8(
    integral: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    mode: str = "minmax",
) -> np.ndarray:
    """Convert float integral image to uint8 using explicit, reproducible normalization."""

    img = np.asarray(integral, dtype=np.float32)
    mask = np.ones(img.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    vals = img[mask] if mask.any() else img.ravel()
    if mode == "minmax":
        lo, hi = float(vals.min()), float(vals.max())
    elif mode == "p1_p99":
        lo, hi = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.0))
    elif mode == "unit_clip":
        lo, hi = 0.0, 1.0
    else:
        raise ValueError(f"Unsupported normalization mode: {mode}")
    scaled = np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


class PlanarAOSRenderer:
    """Vectorized PyTorch projective planar AOS integral renderer (CPU / MPS / CUDA).

    Given ``N`` calibrated source images ``(N, H, W)`` with extrinsics ``M3x4`` and
    intrinsics ``K``, renders the synthetic-aperture integral image from a virtual camera
    ``M_virt = [R_v | t_v]`` onto a 3D Synthetic Focal Plane (SFP) defined in the virtual
    camera's optical frame by distance ``d`` along ``+z_v`` and tilt angles
    ``(tilt_x_deg, tilt_y_deg)``.

    Exact identity property: when ``M_virt == M_k`` for one of the source views ``k``,
    every pixel ``(u, v)`` on any focal plane maps back to ``(u, v)`` in source view ``k``
    with zero geometric distortion (``H_{k -> v} = I``).
    """

    def __init__(
        self,
        images_norm: np.ndarray,
        extrinsics_m3x4: np.ndarray,
        intrinsics_k: np.ndarray,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        imgs = np.asarray(images_norm, dtype=np.float32)
        if imgs.ndim != 3:
            raise ValueError(f"Expected images_norm shape (N, H, W), got {imgs.shape}")
        Ms = np.asarray(extrinsics_m3x4, dtype=np.float64)
        if Ms.ndim != 3 or Ms.shape[1:] != (3, 4) or Ms.shape[0] != imgs.shape[0]:
            raise ValueError(f"Expected extrinsics shape (N, 3, 4), got {Ms.shape}")
        K = np.asarray(intrinsics_k, dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"Expected 3x3 intrinsics K, got {K.shape}")

        self.device = torch.device(device)
        self.num_views, self.height, self.width = imgs.shape
        self.K = K
        self.K_inv = np.linalg.inv(K)
        self.extrinsics = Ms
        self.centers = np.stack([camera_center_from_m3x4(m) for m in Ms], axis=0)

        self._imgs_t = torch.from_numpy(imgs).unsqueeze(1).to(self.device)  # (N, 1, H, W)
        self._Rs_t = torch.from_numpy(Ms[:, :, :3].astype(np.float32)).to(self.device)  # (N, 3, 3)
        self._ts_t = torch.from_numpy(Ms[:, :, 3].astype(np.float32)).to(self.device)  # (N, 3)
        self._K_t = torch.from_numpy(K.astype(np.float32)).to(self.device)

        ys, xs = np.meshgrid(
            np.arange(self.height, dtype=np.float64),
            np.arange(self.width, dtype=np.float64),
            indexing="ij",
        )
        rays_cam = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ self.K_inv.T  # (H, W, 3)
        self._rays_cam_t = torch.from_numpy(rays_cam.astype(np.float32)).to(self.device)

    @torch.inference_mode()
    def render(
        self,
        virtual_m3x4: np.ndarray,
        *,
        distance_d: float,
        tilt_x_deg: float = 0.0,
        tilt_y_deg: float = 0.0,
        view_indices: Sequence[int] | np.ndarray | None = None,
        min_overlap_frac: float = 0.50,
        chunk_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render ``(integral_f32, overlap_count_f32, valid_mask_bool)`` onto SFP ``(d, tx, ty)``."""

        if distance_d <= 1e-4:
            raise ValueError(f"Focal plane distance_d must be > 0, got {distance_d}")
        Mv = np.asarray(virtual_m3x4, dtype=np.float64)
        Rv = Mv[:, :3]
        Cv = camera_center_from_m3x4(Mv)

        # Focal plane in virtual camera coordinates: n_cam . (p_cam - [0, 0, d]) = 0
        ax = math.radians(float(tilt_x_deg))
        ay = math.radians(float(tilt_y_deg))
        n_cam = np.array(
            [math.sin(ay), -math.sin(ax) * math.cos(ay), math.cos(ax) * math.cos(ay)],
            dtype=np.float32,
        )
        n_t = torch.from_numpy(n_cam).to(self.device)
        denom = (self._rays_cam_t * n_t).sum(dim=-1, keepdim=True)
        front_plane = denom[..., 0] > 1e-4
        lam = (float(distance_d) * float(n_cam[2])) / denom.clamp(min=1e-4)
        p_cam = lam * self._rays_cam_t  # (H, W, 3)

        # Map virtual camera 3D points to world frame: P_w = R_v^T @ p_cam + C_v
        Rv_t = torch.from_numpy(Rv.astype(np.float32)).to(self.device)
        Cv_t = torch.from_numpy(Cv.astype(np.float32)).to(self.device)
        P_world = (p_cam.reshape(-1, 3) @ Rv_t) + Cv_t  # (HW, 3)

        if view_indices is None:
            idx_arr = np.arange(self.num_views, dtype=np.int64)
        else:
            idx_arr = np.asarray(list(view_indices), dtype=np.int64)
        n_sel = len(idx_arr)
        if n_sel == 0:
            raise ValueError("view_indices must be non-empty")

        acc = torch.zeros((self.height, self.width), dtype=torch.float32, device=self.device)
        cnt = torch.zeros((self.height, self.width), dtype=torch.float32, device=self.device)
        hw = self.height * self.width

        for start in range(0, n_sel, chunk_size):
            batch_idx = idx_arr[start : start + chunk_size]
            b_t = torch.as_tensor(batch_idx, dtype=torch.long, device=self.device)
            Rs = self._Rs_t[b_t]  # (B, 3, 3)
            ts = self._ts_t[b_t]  # (B, 3)
            imgs = self._imgs_t[b_t]  # (B, 1, H, W)
            # Project world points into each camera: Pc = P_world @ R^T + t
            # Shape: (B, HW, 3)
            Pc = torch.einsum("nc,bkc->bnk", P_world, Rs) + ts.unsqueeze(1)
            z = Pc[:, :, 2:3]
            proj = torch.matmul(Pc, self._K_t.T)
            uv = proj[:, :, :2] / z.clamp(min=1e-4)
            gx = (uv[:, :, 0] / float(self.width - 1)) * 2.0 - 1.0
            gy = (uv[:, :, 1] / float(self.height - 1)) * 2.0 - 1.0
            eps_b = 1e-4
            valid = (
                (z[:, :, 0] > 1e-4)
                & (gx >= -1.0 - eps_b)
                & (gx <= 1.0 + eps_b)
                & (gy >= -1.0 - eps_b)
                & (gy <= 1.0 + eps_b)
            ).reshape(-1, self.height, self.width)
            valid = valid & front_plane.unsqueeze(0)
            grid = torch.stack([gx.clamp(-1.0, 1.0), gy.clamp(-1.0, 1.0)], dim=-1).reshape(-1, self.height, self.width, 2)
            sampled = F.grid_sample(
                imgs,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )[:, 0]
            vf = valid.float()
            acc += (sampled * vf).sum(dim=0)
            cnt += vf.sum(dim=0)

        integral = (acc / cnt.clamp(min=1.0)).detach().cpu().numpy()
        overlap = cnt.detach().cpu().numpy()
        valid_mask = overlap >= max(1.0, float(min_overlap_frac) * float(n_sel))
        return integral, overlap, valid_mask


@dataclass
class OptimizationResult:
    method: str
    objective_name: str
    best_d: float
    best_tx_deg: float
    best_ty_deg: float
    best_objective: float
    evaluations: int
    metrics_at_optimum: dict[str, float]


def optimize_focal_plane_grid_and_slsqp(
    renderer: PlanarAOSRenderer,
    virtual_m3x4: np.ndarray,
    *,
    d_bounds: tuple[float, float],
    tilt_bounds_deg: tuple[float, float] = (-6.0, 6.0),
    d_steps: int = 13,
    tilt_steps: int = 5,
    view_indices: Sequence[int] | np.ndarray | None = None,
    objective_name: str = "glv",
    run_slsqp: bool = True,
    slsqp_maxiter: int = 25,
) -> tuple[OptimizationResult, OptimizationResult | None]:
    """Optimize SFP ``(d, tx, ty)`` via bounded deterministic grid search and optional SLSQP.

    Follows Kurmi, Schedl & Bimber (2020): maximizes Gray Level Variance (``glv``) or
    sample-normalized variance (``n_var``).  Also supports conventional baselines
    (``tenengrad``, ``laplacian_var``) for ablation comparisons.
    """

    n_views = renderer.num_views if view_indices is None else len(list(view_indices))
    d_lo, d_hi = float(d_bounds[0]), float(d_bounds[1])
    t_lo, t_hi = float(tilt_bounds_deg[0]), float(tilt_bounds_deg[1])

    eval_count = 0

    # Fixed central ROI prevents shrinking valid-overlap borders from gaming Var[X]
    # when tilting (tx, ty) or shifting depth d (faithful to Kurmi et al. 2020).
    margin_h = max(4, int(round(renderer.height * 0.15)))
    margin_w = max(4, int(round(renderer.width * 0.15)))
    fixed_roi = np.zeros((renderer.height, renderer.width), dtype=bool)
    fixed_roi[margin_h : renderer.height - margin_h, margin_w : renderer.width - margin_w] = True

    def eval_params(d_val: float, tx_val: float, ty_val: float) -> tuple[float, dict[str, float]]:
        nonlocal eval_count
        eval_count += 1
        im, _, mask = renderer.render(
            virtual_m3x4,
            distance_d=d_val,
            tilt_x_deg=tx_val,
            tilt_y_deg=ty_val,
            view_indices=view_indices,
        )
        # Require at least 85% of the fixed central ROI to have sufficient multi-view overlap
        if float((mask & fixed_roi).sum()) / float(fixed_roi.sum()) < 0.85:
            return 0.0, {"glv": 0.0, "n_var": 0.0, "tenengrad": 0.0, "laplacian_var": 0.0, "valid_frac": float(mask.mean())}
        m = compute_focus_metrics(im, fixed_roi, n_views=n_views, min_valid_frac=0.20)
        return float(m[objective_name]), m

    # Stage 1: Deterministic 1D depth sweep at (0, 0) tilt, then 2D tilt grid at best depth
    best_d_val, best_d_score = (d_lo + d_hi) / 2.0, -1.0
    for d_cand in np.linspace(d_lo, d_hi, d_steps):
        sc, _ = eval_params(float(d_cand), 0.0, 0.0)
        if sc > best_d_score:
            best_d_score, best_d_val = sc, float(d_cand)

    # Local 3D deterministic grid around best_d_val
    d_step = (d_hi - d_lo) / max(d_steps - 1, 1)
    d_local = np.clip(
        [best_d_val - 0.5 * d_step, best_d_val, best_d_val + 0.5 * d_step],
        d_lo,
        d_hi,
    )
    best_grid = (-1.0, best_d_val, 0.0, 0.0, {})
    for d_cand in np.unique(d_local):
        for tx_cand in np.linspace(t_lo, t_hi, tilt_steps):
            for ty_cand in np.linspace(t_lo, t_hi, tilt_steps):
                sc, met = eval_params(float(d_cand), float(tx_cand), float(ty_cand))
                if sc > best_grid[0]:
                    best_grid = (sc, float(d_cand), float(tx_cand), float(ty_cand), met)

    grid_res = OptimizationResult(
        method="deterministic_grid",
        objective_name=objective_name,
        best_d=best_grid[1],
        best_tx_deg=best_grid[2],
        best_ty_deg=best_grid[3],
        best_objective=best_grid[0],
        evaluations=eval_count,
        metrics_at_optimum=best_grid[4],
    )

    if not run_slsqp:
        return grid_res, None

    # Stage 2: Local SLSQP refinement in scaled coordinates (d, tx/10, ty/10) with O(10) objective scale
    slsqp_evals = 0
    obj_scale = 1e4

    def neg_obj(x_scaled: np.ndarray) -> float:
        nonlocal slsqp_evals
        slsqp_evals += 1
        d_c = float(np.clip(x_scaled[0], d_lo, d_hi))
        tx_c = float(np.clip(x_scaled[1] * 10.0, t_lo, t_hi))
        ty_c = float(np.clip(x_scaled[2] * 10.0, t_lo, t_hi))
        im, _, mask = renderer.render(
            virtual_m3x4,
            distance_d=d_c,
            tilt_x_deg=tx_c,
            tilt_y_deg=ty_c,
            view_indices=view_indices,
        )
        if float((mask & fixed_roi).sum()) / float(fixed_roi.sum()) < 0.85:
            return 0.0
        m = compute_focus_metrics(im, fixed_roi, n_views=n_views, min_valid_frac=0.20)
        return -obj_scale * float(m[objective_name])

    opt = optimize.minimize(
        neg_obj,
        x0=np.array([grid_res.best_d, grid_res.best_tx_deg / 10.0, grid_res.best_ty_deg / 10.0], dtype=np.float64),
        method="SLSQP",
        bounds=[(d_lo, d_hi), (t_lo / 10.0, t_hi / 10.0), (t_lo / 10.0, t_hi / 10.0)],
        options={"maxiter": slsqp_maxiter, "eps": 0.05, "ftol": 1e-6},
    )
    cand_d = float(np.clip(opt.x[0], d_lo, d_hi))
    cand_tx = float(np.clip(opt.x[1] * 10.0, t_lo, t_hi))
    cand_ty = float(np.clip(opt.x[2] * 10.0, t_lo, t_hi))
    im_s, _, mask_s = renderer.render(
        virtual_m3x4,
        distance_d=cand_d,
        tilt_x_deg=cand_tx,
        tilt_y_deg=cand_ty,
        view_indices=view_indices,
    )
    met_s = compute_focus_metrics(im_s, fixed_roi, n_views=n_views, min_valid_frac=0.20)
    sc_s = float(met_s[objective_name])
    # Guarantee SLSQP never degrades below its deterministic starting point
    if sc_s < grid_res.best_objective:
        slsqp_res = OptimizationResult(
            method="grid_plus_slsqp",
            objective_name=objective_name,
            best_d=grid_res.best_d,
            best_tx_deg=grid_res.best_tx_deg,
            best_ty_deg=grid_res.best_ty_deg,
            best_objective=grid_res.best_objective,
            evaluations=eval_count + slsqp_evals,
            metrics_at_optimum=grid_res.metrics_at_optimum,
        )
    else:
        slsqp_res = OptimizationResult(
            method="grid_plus_slsqp",
            objective_name=objective_name,
            best_d=cand_d,
            best_tx_deg=cand_tx,
            best_ty_deg=cand_ty,
            best_objective=sc_s,
            evaluations=eval_count + slsqp_evals,
            metrics_at_optimum=met_s,
        )
    return grid_res, slsqp_res


def generate_synthetic_occluded_thermal_lightfield(
    *,
    grid_n: int = 5,
    aperture_span: float = 4.0,
    img_size: int = 128,
    d_true: float = 8.0,
    tx_true_deg: float = 3.5,
    ty_true_deg: float = -2.5,
    occluder_z: float = 3.5,
    occlusion_density: float = 0.65,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Generate a controlled 3D synthetic occluded thermal light field with exact ground truth.

    Creates ``grid_n x grid_n`` downward-looking pinhole cameras on ``z = 0``, a tilted
    ground plane at ``(d_true, tx_true_deg, ty_true_deg)`` containing warm Gaussian
    person-like targets, and an elevated foliage occluder plane at ``z = occluder_z`` with
    structured Bernoulli patches of density ``occlusion_density`` (higher-frequency cold/cool
    foliage texture that misleads conventional gradient/Laplacian focus metrics while GLV
    recovers the ground plane!).
    """

    rng = np.random.default_rng(seed)
    K = flir_rectified_intrinsics(width=img_size, height=img_size)
    K_inv = np.linalg.inv(K)

    # Camera grid centered at (0, 0, 0)
    coords = np.linspace(-aperture_span / 2.0, aperture_span / 2.0, grid_n)
    extrinsics: list[np.ndarray] = []
    for cy in coords:
        for cx in coords:
            M = np.zeros((3, 4), dtype=np.float64)
            M[:, :3] = np.eye(3)
            M[:, 3] = np.array([-cx, -cy, 0.0])  # C = -R^T t = (cx, cy, 0)
            extrinsics.append(M)
    extrinsics_arr = np.stack(extrinsics, axis=0)
    center_idx = len(extrinsics) // 2

    # Ground plane normal & 5 warm human-sized targets on ground plane (in world XY)
    ax, ay = math.radians(tx_true_deg), math.radians(ty_true_deg)
    n_ground = np.array([math.sin(ay), -math.sin(ax) * math.cos(ay), math.cos(ax) * math.cos(ay)])
    p0_ground = np.array([0.0, 0.0, d_true])
    targets_xy = np.array(
        [
            [-1.9, -1.6],
            [1.8, -1.5],
            [0.0, 0.1],
            [-1.7, 1.8],
            [1.9, 1.7],
        ],
        dtype=np.float64,
    )

    # Volumetric 3-layer 3D canopy occluder (physically faithful to Kurmi et al. 2019/2020)
    # Per-layer density p_layer chosen so combined occlusion = 1 - (1 - p_layer)^3 = occlusion_density
    occ_res = 256
    occ_extent = 7.0
    layer_zs = [occluder_z - 1.0, occluder_z, occluder_z + 1.0]
    layers_mask: list[np.ndarray] = []
    layers_temp: list[np.ndarray] = []
    if occlusion_density > 0.0:
        p_layer = 1.0 - (1.0 - float(occlusion_density)) ** (1.0 / len(layer_zs))
        for _ in layer_zs:
            raw_noise = ndimage.gaussian_filter(rng.standard_normal((occ_res, occ_res)), sigma=2.0)
            thresh = np.percentile(raw_noise, 100.0 * (1.0 - p_layer))
            layers_mask.append((raw_noise >= thresh).astype(np.float32))
            leaf_tex = ndimage.gaussian_filter(rng.standard_normal((occ_res, occ_res)), sigma=0.7)
            leaf_tex = (leaf_tex - leaf_tex.min()) / max(float(leaf_tex.max() - leaf_tex.min()), 1e-6)
            layers_temp.append((0.14 + 0.14 * leaf_tex).astype(np.float32))

    ys, xs = np.meshgrid(np.arange(img_size, dtype=np.float64), np.arange(img_size, dtype=np.float64), indexing="ij")
    rays = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ K_inv.T  # (H, W, 3)

    images: list[np.ndarray] = []
    for M in extrinsics_arr:
        C = camera_center_from_m3x4(M)
        # Intersect rays with tilted ground plane
        denom = np.sum(rays * n_ground, axis=-1, keepdims=True)
        lam_g = np.dot(p0_ground - C, n_ground) / np.clip(denom, 1e-6, None)
        Pg = C + lam_g * rays
        # Ground base temperature + warm human blobs (sigma ~ 0.18 world units)
        ground_val = np.full((img_size, img_size), 0.25, dtype=np.float32)
        for tx, ty in targets_xy:
            r2 = (Pg[..., 0] - tx) ** 2 + (Pg[..., 1] - ty) ** 2
            ground_val += (0.72 * np.exp(-0.5 * r2 / (0.18**2))).astype(np.float32)

        # Intersect rays front-to-back through volumetric 3D canopy layers
        img = ground_val.copy()
        if occlusion_density > 0.0:
            occluded = np.zeros((img_size, img_size), dtype=bool)
            for lz, lmask, ltemp in zip(layer_zs, layers_mask, layers_temp):
                lam_o = (lz - C[2]) / np.clip(rays[..., 2:3], 1e-6, None)
                Po = C + lam_o * rays
                ox = np.clip(((Po[..., 0] + occ_extent) / (2.0 * occ_extent)) * (occ_res - 1), 0, occ_res - 1).astype(int)
                oy = np.clip(((Po[..., 1] + occ_extent) / (2.0 * occ_extent)) * (occ_res - 1), 0, occ_res - 1).astype(int)
                hit = (~occluded) & (lmask[oy, ox] > 0.5)
                img = np.where(hit, ltemp[oy, ox], img)
                occluded |= hit
        img = np.clip(img + rng.normal(0.0, 0.008, size=img.shape).astype(np.float32), 0.0, 1.0)
        images.append(img)

    return {
        "images": np.stack(images, axis=0),
        "extrinsics": extrinsics_arr,
        "intrinsics": K,
        "virtual_m3x4": extrinsics_arr[center_idx],
        "center_idx": center_idx,
        "d_true": d_true,
        "tx_true_deg": tx_true_deg,
        "ty_true_deg": ty_true_deg,
        "occluder_z": occluder_z,
        "occlusion_density": occlusion_density,
    }
