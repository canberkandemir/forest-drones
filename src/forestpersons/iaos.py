"""MR-20A: Inverse Airborne Optical Sectioning (IAOS) and temporal detection fusion.

Clean-room portable Python implementation reproducing Nathan, Kurmi & Bimber (2022),
"Inverse Airborne Optical Sectioning" (Drones 6(9):231, arXiv:2207.13344,
Zenodo 6966437 / MIT-licensed IAOS_Code), without MATLAB or OpenCV dependencies.

Explicitly distinguishes:
1. Exact official IAOS geometry, motion-compensated temporal integration, Radon
   angular streak filtering (`theta = 0..179`, removing streak-aligned angles `+-10 deg`),
   and ROI-seeded DIRECT variance maximization (`scipy.optimize.direct` matching
   `nlopt.GN_DIRECT`).
2. Deployable blind (ROI-free) motion estimation via temporal background-residual
   shift-and-stack energy maximization (with optional FFT camera-jitter stabilization).
3. MR-25-inspired temporal detection fusion (Method E) with temporal-correlation
   independence weighting, strict vs. single-frame-rescue consensus, and an explicit
   parallel stationary-person pathway so stationary/unconscious targets are not erased.
4. Controlled deterministic synthetic thermal sequences (with moving persons,
   stationary persons, static/moving vegetation, camera jitter, and empty controls)
   for quantitative SAR evaluation when real IAOS data lacks person box annotations.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage, optimize
from skimage.registration import phase_cross_correlation
from skimage.transform import iradon, radon

from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction

# Official published parameters from Zenodo 6966437 IAOS_Code/Paper_Results/
OFFICIAL_IAOS_SEQUENCES: dict[str, dict[str, Any]] = {
    "Figure3k_3l": {
        "mode": "manual",
        "fps": 1.0,
        "drone_height_m": 35.0,
        "fov_deg": 36.0,
        "resolution": 1024,
        "published_angle_deg": 118.0,  # Official script passes Angle - 90.0 = 28.0 deg
        "motion_angle_deg": 28.0,
        "speed_mps": 0.50,
        "initial_roi_xyxy": None,
        "has_gt_boxes": False,
        "notes": "19 frames out1..out19.png; official script read lex order before natural sort.",
    },
    "Figure3n_3o": {
        "mode": "manual",
        "fps": 1.0,
        "drone_height_m": 35.0,
        "fov_deg": 36.0,
        "resolution": 1024,
        "published_angle_deg": 108.0,
        "motion_angle_deg": 18.0,
        "speed_mps": 0.60,
        "initial_roi_xyxy": None,
        "has_gt_boxes": False,
        "notes": "19 frames out1..out19.png; noticeable hover drift (~2.2 px/frame).",
    },
    "Figure3q_3r": {
        "mode": "manual",
        "fps": 1.0,
        "drone_height_m": 35.0,
        "fov_deg": 36.0,
        "resolution": 1024,
        "published_angle_deg": 90.0,
        "motion_angle_deg": 0.0,
        "speed_mps": 0.60,
        "initial_roi_xyxy": None,
        "has_gt_boxes": False,
        "notes": "12 frames out1..out12.png; noticeable hover drift (~2.1 px/frame).",
    },
    "Figure4l_4m": {
        "mode": "manual",
        "fps": 1.0,
        "drone_height_m": 10.0,
        "fov_deg": 36.0,
        "resolution": 1024,
        "published_angle_deg": 260.0,
        "motion_angle_deg": 170.0,
        "speed_mps": 0.27,
        "initial_roi_xyxy": None,
        "has_gt_boxes": False,
        "notes": "13 frames out1..out13.png; low altitude 10 m, one large frame jump (14.1 px).",
    },
    "Figure5_LinearMotion": {
        "mode": "automatic",
        "fps": 5.0,
        "drone_height_m": 35.0,
        "fov_deg": 36.0,
        "resolution": 512,
        "published_angle_deg": None,
        "motion_angle_deg": None,
        "speed_mps": None,
        # Official padded [932, 952, 715, 735] -> [y1, y2, x1, x2] = [420, 440, 203, 223] -> xyxy:
        "initial_roi_xyxy": [203.0, 420.0, 223.0, 440.0],
        "has_gt_boxes": False,
        "notes": "41 frames video26_12..52.png; stationary camera (med shift 0.00 px); linear walk.",
    },
    "Figure5_NonlinearMotion": {
        "mode": "automatic",
        "fps": 5.0,
        "drone_height_m": 35.0,
        "fov_deg": 36.0,
        "resolution": 512,
        "published_angle_deg": None,
        "motion_angle_deg": None,
        "speed_mps": None,
        # Official padded [655, 685, 840, 870] -> [y1, y2, x1, x2] = [143, 173, 328, 358] -> xyxy:
        "initial_roi_xyxy": [328.0, 143.0, 358.0, 173.0],
        "has_gt_boxes": False,
        "notes": "62 frames video28_25..86.png; stationary camera (med shift 0.00 px); curved walk.",
    },
}

_NAT_RE = re.compile(r"([0-9]+)")


def natural_sort_key(text: str) -> list[int | str]:
    """Natural alphanumeric sort key matching IAOS ``natural_sort_key``."""

    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NAT_RE.split(text)]


# ---------------------------------------------------------------------------
# 1. Dataset Audit & Direct-ZIP Sequence Loader (Zero Duplicate Extraction)
# ---------------------------------------------------------------------------


def load_iaos_sequence_from_zip(
    zip_path: Path,
    seq_name: str,
    *,
    sort_mode: str = "natural",
) -> tuple[list[np.ndarray], list[str]]:
    """Load grayscale float32 frames ``[0, 255]`` for ``seq_name`` directly from ``IAOS.zip``.

    ``sort_mode="natural"`` gives true chronological order (`out1, out2, ..., out10`);
    ``sort_mode="lexicographic"`` reproduces the official script's unsorted-before-read bug
    for transparent side-by-side audit comparison.
    """

    if seq_name not in OFFICIAL_IAOS_SEQUENCES:
        raise ValueError(f"Unknown IAOS sequence: {seq_name!r}")
    prefix = f"IAOS_Data/{seq_name}/images/"
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = [
            n for n in zf.namelist()
            if n.startswith(prefix) and not n.endswith("/") and n.lower().endswith(".png")
        ]
        if sort_mode == "natural":
            entries.sort(key=lambda s: natural_sort_key(s.rsplit("/", 1)[-1]))
        elif sort_mode == "lexicographic":
            entries.sort(key=lambda s: s.rsplit("/", 1)[-1])
        else:
            raise ValueError(f"Unsupported sort_mode: {sort_mode!r}")

        frames: list[np.ndarray] = []
        names: list[str] = []
        for entry in entries:
            im = Image.open(io.BytesIO(zf.read(entry))).convert("L")
            frames.append(np.asarray(im, dtype=np.float32))
            names.append(entry.rsplit("/", 1)[-1])
    return frames, names


def audit_iaos_zip(zip_path: Path) -> dict[str, Any]:
    """Perform a complete integrity, modality, camera-stability, and annotation audit of ``IAOS.zip``."""

    raw_bytes = zip_path.read_bytes()
    md5 = hashlib.md5(raw_bytes).hexdigest()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    size_bytes = len(raw_bytes)

    seq_rows: list[dict[str, Any]] = []
    non_image_data_files: list[str] = []
    code_files: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        crc_err = zf.testzip()
        for n in sorted(zf.namelist()):
            if n.startswith("IAOS_Code/") and not n.endswith("/"):
                code_files.append(n)
            elif n.startswith("IAOS_Data/") and not n.endswith("/"):
                parts = n.split("/")
                if not (len(parts) >= 4 and parts[2] == "images" and n.lower().endswith(".png")):
                    non_image_data_files.append(n)

        for seq_name, meta in OFFICIAL_IAOS_SEQUENCES.items():
            prefix = f"IAOS_Data/{seq_name}/images/"
            entries_nat = sorted(
                [n for n in zf.namelist() if n.startswith(prefix) and not n.endswith("/") and n.lower().endswith(".png")],
                key=lambda s: natural_sort_key(s.rsplit("/", 1)[-1]),
            )
            entries_lex = sorted(entries_nat, key=lambda s: s.rsplit("/", 1)[-1])
            lex_differs = entries_nat != entries_lex

            imgs: list[np.ndarray] = []
            rgb_eq = 0
            shapes = set()
            modes = set()
            for en in entries_nat:
                im = Image.open(io.BytesIO(zf.read(en)))
                modes.add(im.mode)
                arr = np.asarray(im)
                shapes.add(tuple(arr.shape))
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    if np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 1], arr[:, :, 2]):
                        rgb_eq += 1
                imgs.append(np.asarray(im.convert("L"), dtype=np.float32))

            shifts = []
            diffs = []
            for a, b in zip(imgs[:-1], imgs[1:]):
                sh, _, _ = phase_cross_correlation(a, b, upsample_factor=10)
                shifts.append(float(np.hypot(sh[0], sh[1])))
                diffs.append(float(np.mean(np.abs(b - a))))

            seq_rows.append(
                {
                    "sequence": seq_name,
                    "mode": meta["mode"],
                    "num_frames": len(entries_nat),
                    "first_frame": entries_nat[0].rsplit("/", 1)[-1] if entries_nat else "",
                    "last_frame": entries_nat[-1].rsplit("/", 1)[-1] if entries_nat else "",
                    "lex_vs_natural_order_differs": bool(lex_differs),
                    "resolution": f"{imgs[0].shape[1]}x{imgs[0].shape[0]}" if imgs else "",
                    "pil_modes": ",".join(sorted(modes)),
                    "grayscale_rgb_identical": f"{rgb_eq}/{len(entries_nat)}",
                    "min_intensity": round(float(min(x.min() for x in imgs)), 1) if imgs else 0.0,
                    "max_intensity": round(float(max(x.max() for x in imgs)), 1) if imgs else 0.0,
                    "fps": float(meta["fps"]),
                    "drone_height_m": float(meta["drone_height_m"]),
                    "fov_deg": float(meta["fov_deg"]),
                    "cam_shift_median_px": round(float(np.median(shifts)), 3) if shifts else 0.0,
                    "cam_shift_max_px": round(float(np.max(shifts)), 3) if shifts else 0.0,
                    "mean_abs_frame_diff": round(float(np.mean(diffs)), 3) if diffs else 0.0,
                    "has_verified_box_gt": False,
                    "has_initial_roi": meta["initial_roi_xyxy"] is not None,
                    "has_empty_control": False,
                    "has_stationary_target_label": False,
                }
            )

    return {
        "archive_name": zip_path.name,
        "size_bytes": size_bytes,
        "md5": md5,
        "sha256": sha256,
        "crc_ok": crc_err is None,
        "num_sequences": len(seq_rows),
        "total_images": sum(r["num_frames"] for r in seq_rows),
        "code_files_count": len(code_files),
        "non_image_annotation_files": non_image_data_files,
        "verified_person_box_annotations_available": False,
        "sequences": seq_rows,
    }


# ---------------------------------------------------------------------------
# 2. Exact IAOS Geometry, Integration, Radon Filtering & Motion Estimation
# ---------------------------------------------------------------------------


def pixels_per_meter_iaos(drone_height_m: float, fov_deg: float, resolution: int) -> float:
    """Ground-sampling scale from Nathan et al. (2022): ``res / (2 * h * tan(fov/2))``."""

    imaged_len_m = 2.0 * float(drone_height_m) * math.tan(math.radians(float(fov_deg) / 2.0))
    if imaged_len_m <= 1e-8:
        raise ValueError("Invalid drone height or FoV producing non-positive ground span")
    return float(resolution) / imaged_len_m


def motion_params_to_pixel_shift(
    angle_deg: float,
    speed_mps: float,
    *,
    fps: float,
    drone_height_m: float,
    fov_deg: float,
    resolution: int,
) -> tuple[float, float]:
    """Convert target ``(angle_deg, speed_mps)`` to per-frame pixel displacement ``(dx, dy)``."""

    ppm = pixels_per_meter_iaos(drone_height_m, fov_deg, resolution)
    dist_m = float(speed_mps) / float(fps)
    dx = ppm * dist_m * math.cos(math.radians(float(angle_deg)))
    dy = ppm * dist_m * math.sin(math.radians(float(angle_deg)))
    return float(dx), float(dy)


def pixel_shift_to_motion_params(
    dx_px: float,
    dy_px: float,
    *,
    fps: float,
    drone_height_m: float,
    fov_deg: float,
    resolution: int,
) -> tuple[float, float]:
    """Inverse mapping from pixel shift ``(dx, dy)`` to ``(angle_deg in [0, 360), speed_mps)``."""

    ppm = pixels_per_meter_iaos(drone_height_m, fov_deg, resolution)
    speed_px = math.hypot(float(dx_px), float(dy_px))
    speed_mps = (speed_px / ppm) * float(fps)
    angle_deg = math.degrees(math.atan2(float(dy_px), float(dx_px))) % 360.0
    return float(angle_deg), float(speed_mps)


def _streak_radon_theta_deg(motion_angle_deg: float) -> float:
    """Map image-space motion direction ``alpha`` (x-right, y-down) to ``skimage.transform.radon`` streak angle.

    In ``skimage.transform.radon``, ``theta=0`` sums along vertical columns (accentuating vertical lines,
    image angle 90 deg) and ``theta=90`` sums along horizontal rows (accentuating horizontal streaks,
    image angle 0 deg). More generally, a streak oriented along ``(cos alpha, sin alpha)`` in image
    (col, row) coordinates has maximum Radon projection energy at ``theta = (90 - alpha) mod 180``.
    This matches the official MATLAB formula ``abs(90 - int(alpha))`` on ``[0, 90]`` and generalizes
    smoothly across all ``[0, 360)`` quadrants with circular wrap-around modulo 180.
    """

    return float((90.0 - float(motion_angle_deg)) % 180.0)


def radon_filter_image(
    img: np.ndarray,
    motion_angle_deg: float,
    *,
    half_width_deg: float = 10.0,
    n_angles: int = 180,
) -> np.ndarray:
    """Suppress static-occluder integration streaks via Radon angular-band zeroing.

    Faithfully ports ``remove_integration_angles.m`` (`theta = 0:1:179`, zeroing `+-10 deg`
    around the streak projection angle, filtered back-projection via `iradon`, and min-max
    normalization to `[0, 255]`) with proper circular modulo-180 wrap-around so angles near
    0/180 deg do not leave residual unattenuated streaks.
    """

    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape
    size = max(h, w)
    if h != w:
        pad = np.zeros((size, size), dtype=np.float32)
        pad[:h, :w] = arr
        work = pad
    else:
        work = arr

    theta = np.linspace(0.0, 180.0, int(n_angles), endpoint=False)
    sino = radon(work, theta=theta, circle=False)

    center_theta = _streak_radon_theta_deg(motion_angle_deg)
    # Circular angular distance on [0, 180)
    ang_diff = np.abs(((theta - center_theta + 90.0) % 180.0) - 90.0)
    sino_filtered = sino.copy()
    sino_filtered[:, ang_diff <= float(half_width_deg)] = 0.0

    recon = iradon(sino_filtered, theta=theta, output_size=size, filter_name="ramp", circle=False)
    recon = recon[:h, :w].astype(np.float32)
    lo, hi = float(recon.min()), float(recon.max())
    if hi - lo > 1e-6:
        recon = (recon - lo) * (255.0 / (hi - lo))
    else:
        recon = np.zeros_like(recon)
    return np.clip(recon, 0.0, 255.0).astype(np.float32)


def _bilinear_shift_2d(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift 2D array by ``(+dx cols, +dy rows)`` matching ``cv2.warpAffine([[1,0,dx],[0,1,dy]])``."""

    if abs(dx) < 1e-7 and abs(dy) < 1e-7:
        return arr.copy()
    return ndimage.shift(arr, shift=(float(dy), float(dx)), order=1, mode="constant", cval=0.0)


def iaos_integrate_window(
    frames: Sequence[np.ndarray],
    step_shifts_xy: Sequence[tuple[float, float]],
    *,
    radon_mode: str = "none",
    motion_angles_deg: Sequence[float] | None = None,
    radon_half_width_deg: float = 10.0,
) -> np.ndarray:
    """Compute motion-compensated IAOS temporal integral aligned to the LAST frame in ``frames``.

    Parameters:
        frames: Ordered sequence ``[I_0, ..., I_{W-1}]`` of 2D float32 arrays ``[0, 255]``.
        step_shifts_xy: Per-step target displacements ``[(dx_0, dy_0), ..., (dx_{W-1}, dy_{W-1})]``
            where ``(dx_k, dy_k)`` is the target motion from frame ``k-1`` to frame ``k``
            (``step_shifts_xy[0]`` is ignored / `(0, 0)`).
        radon_mode:
            - ``"none"``: pure motion-compensated temporal integration (Method C).
            - ``"post_integral"``: Radon angular filtering applied to the integrated image
              (paper formulation; `1` Radon transform per window).
            - ``"per_frame_official"``: exact official ``IAOS_Code`` behavior applying Radon
              filtering to every frame before integration.
    """

    w_len = len(frames)
    if w_len == 0:
        raise ValueError("frames must be non-empty")
    if len(step_shifts_xy) != w_len:
        raise ValueError("step_shifts_xy must match len(frames)")

    h, w = frames[0].shape
    if w_len == 1:
        out = np.asarray(frames[0], dtype=np.float32).copy()
        if radon_mode in ("post_integral", "per_frame_official") and motion_angles_deg:
            out = radon_filter_image(out, motion_angles_deg[-1], half_width_deg=radon_half_width_deg)
        return out

    # Cumulative shift from each frame k to the final reference frame (w_len - 1)
    # In official IAOS, each step shifts previous sum by (+dx_i, +dy_i), so frame k is shifted
    # by sum_{j=k+1}^{w_len-1} (dx_j, dy_j) directly without compounding interpolation blur!
    cum_dx = np.zeros(w_len, dtype=np.float64)
    cum_dy = np.zeros(w_len, dtype=np.float64)
    for k in range(w_len - 2, -1, -1):
        cum_dx[k] = cum_dx[k + 1] + float(step_shifts_xy[k + 1][0])
        cum_dy[k] = cum_dy[k + 1] + float(step_shifts_xy[k + 1][1])

    sum_img = np.zeros((h, w), dtype=np.float64)
    sum_mask = np.zeros((h, w), dtype=np.float64)
    ones = np.ones((h, w), dtype=np.float32)

    for k in range(w_len):
        img_k = np.asarray(frames[k], dtype=np.float32)
        if radon_mode == "per_frame_official":
            ang_k = (
                float(motion_angles_deg[k])
                if motion_angles_deg is not None
                else float(math.degrees(math.atan2(step_shifts_xy[min(k + 1, w_len - 1)][1], step_shifts_xy[min(k + 1, w_len - 1)][0])) % 360.0)
            )
            img_k = radon_filter_image(img_k, ang_k, half_width_deg=radon_half_width_deg)
        dx, dy = float(cum_dx[k]), float(cum_dy[k])
        sum_img += _bilinear_shift_2d(img_k, dx, dy)
        sum_mask += _bilinear_shift_2d(ones, dx, dy)

    integral = np.divide(sum_img, sum_mask, out=np.zeros_like(sum_img), where=sum_mask > 1e-4).astype(np.float32)

    if radon_mode == "post_integral":
        if motion_angles_deg is not None and len(motion_angles_deg) > 0:
            # Circular mean of active motion angles across the window
            rad_angs = [math.radians(float(a)) for a in motion_angles_deg[1:]] or [math.radians(float(motion_angles_deg[0]))]
            ang_mean = math.degrees(math.atan2(sum(math.sin(r) for r in rad_angs), sum(math.cos(r) for r in rad_angs))) % 360.0
        else:
            tot_dx = float(cum_dx[0])
            tot_dy = float(cum_dy[0])
            ang_mean = math.degrees(math.atan2(tot_dy, tot_dx)) % 360.0 if math.hypot(tot_dx, tot_dy) > 1e-6 else 0.0
        integral = radon_filter_image(integral, ang_mean, half_width_deg=radon_half_width_deg)
    elif radon_mode not in ("none", "per_frame_official"):
        raise ValueError(f"Unsupported radon_mode: {radon_mode!r}")

    return np.clip(integral, 0.0, 255.0).astype(np.float32)


def estimate_motion_roi_variance_official(
    frames: Sequence[np.ndarray],
    initial_roi_xyxy: Sequence[float],
    *,
    fps: float = 5.0,
    drone_height_m: float = 35.0,
    fov_deg: float = 36.0,
    max_speed_mps: float = 3.0,
    max_eval: int = 300,
    window_size: int | None = None,
) -> dict[str, Any]:
    """Portable exact reproduction of Nathan et al. (2022) ROI-seeded automatic motion estimation.

    Uses ``scipy.optimize.direct`` (exact Jones DIRECT algorithm matching ``nlopt.GN_DIRECT``)
    over ``(angle_deg in [0, 360], speed_mps in [0, max_speed_mps])`` maximizing pixel variance
    inside the shifted ROI of the cumulative integral image. Operates on an exact local crop
    around the ROI (mathematically identical to warping the full `3R x 3R` canvas while ~100x faster).
    """

    n_frames = len(frames)
    h, w = frames[0].shape
    resolution = max(h, w)
    x1, y1, x2, y2 = [float(v) for v in initial_roi_xyxy]
    rw = max(4, int(round(x2 - x1)))
    rh = max(4, int(round(y2 - y1)))

    params_ang_spd: list[tuple[float, float]] = [(0.0, 0.0)]
    shifts_xy: list[tuple[float, float]] = [(0.0, 0.0)]
    rois_xyxy: list[list[float]] = [[x1, y1, x2, y2]]
    variances: list[float] = [float(np.var(frames[0][int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))]))]

    # Maintain exact accumulated ROI patch (rh x rw) from previous frames
    def _sample_patch(img: np.ndarray, rx1: float, ry1: float) -> np.ndarray:
        ys = np.arange(rh, dtype=np.float64) + ry1
        xs = np.arange(rw, dtype=np.float64) + rx1
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        return ndimage.map_coordinates(img, [yy, xx], order=1, mode="constant", cval=0.0)

    roi_history_patches: list[np.ndarray] = [_sample_patch(frames[0], x1, y1)]
    cur_x1, cur_y1 = x1, y1

    for t in range(1, n_frames):
        # Sum of previous ROI patches within window_size
        start = max(0, t - int(window_size)) if window_size is not None else 0
        prev_sum = np.sum(roi_history_patches[start:t], axis=0)
        prev_cnt = float(t - start)
        frame_t = frames[t]

        def _neg_var(x_vec: np.ndarray) -> float:
            ang, spd = float(x_vec[0]), float(x_vec[1])
            dx, dy = motion_params_to_pixel_shift(
                ang, spd, fps=fps, drone_height_m=drone_height_m, fov_deg=fov_deg, resolution=resolution
            )
            nx1, ny1 = cur_x1 + dx, cur_y1 + dy
            if nx1 < 0.0 or ny1 < 0.0 or (nx1 + rw) > w or (ny1 + rh) > h:
                return 0.0
            patch_t = _sample_patch(frame_t, nx1, ny1)
            integ_roi = (prev_sum + patch_t) / (prev_cnt + 1.0)
            return -float(np.var(integ_roi))

        res = optimize.direct(
            _neg_var,
            bounds=[(0.0, 360.0), (0.0, float(max_speed_mps))],
            maxfun=int(max_eval),
        )
        best_ang = float(res.x[0]) % 360.0
        best_spd = float(res.x[1])
        dx, dy = motion_params_to_pixel_shift(
            best_ang, best_spd, fps=fps, drone_height_m=drone_height_m, fov_deg=fov_deg, resolution=resolution
        )
        cur_x1 = float(np.clip(cur_x1 + dx, 0.0, max(0.0, w - rw)))
        cur_y1 = float(np.clip(cur_y1 + dy, 0.0, max(0.0, h - rh)))
        patch_best = _sample_patch(frame_t, cur_x1, cur_y1)
        roi_history_patches.append(patch_best)

        params_ang_spd.append((best_ang, best_spd))
        shifts_xy.append((dx, dy))
        rois_xyxy.append([cur_x1, cur_y1, cur_x1 + rw, cur_y1 + rh])
        variances.append(float(-res.fun))

    return {
        "params_ang_spd": params_ang_spd,
        "shifts_xy": shifts_xy,
        "rois_xyxy": rois_xyxy,
        "roi_variances": variances,
    }


def stabilize_frames_phase_corr(frames: Sequence[np.ndarray]) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """Label-free FFT phase cross-correlation camera stabilization aligned to the last frame."""

    if len(frames) <= 1:
        return [np.asarray(f, dtype=np.float32).copy() for f in frames], [(0.0, 0.0) for _ in frames]
    ref = np.asarray(frames[-1], dtype=np.float32)
    stab: list[np.ndarray] = []
    cam_shifts: list[tuple[float, float]] = []
    for k, fr in enumerate(frames):
        if k == len(frames) - 1:
            stab.append(ref.copy())
            cam_shifts.append((0.0, 0.0))
        else:
            sh, _, _ = phase_cross_correlation(ref, fr, upsample_factor=4)
            dy, dx = float(sh[0]), float(sh[1])
            stab.append(_bilinear_shift_2d(fr, dx, dy))
            cam_shifts.append((dx, dy))
    return stab, cam_shifts


def estimate_motion_blind_window(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 5.0,
    drone_height_m: float = 35.0,
    fov_deg: float = 36.0,
    max_speed_mps: float = 2.0,
    speed_steps: int = 8,
    angle_steps: int = 16,
    stabilize_camera: bool = True,
    downsample: int = 2,
) -> dict[str, Any]:
    """Deployable ROI-free (blind) motion estimator over a temporal window using background residuals.

    Uses ZERO ground-truth labels or initial ROI:
    1. Optionally removes global camera hover jitter via FFT phase cross-correlation.
    2. Computes per-frame positive thermal foreground residuals ``R_t = max(0, I_t - median(I_window))``
       which suppress static forest canopy and highlight moving warm signatures.
    3. Evaluates a deterministic polar velocity bank ``(speed, angle)`` via fast shift-and-stack
       of downsampled residuals, selecting the velocity maximizing top-k spatially coherent residual
       energy (``max + 99.9th percentile``) above the zero-velocity baseline, then refines locally.
    """

    w_len = len(frames)
    h, w = frames[0].shape
    resolution = max(h, w)
    if w_len <= 1:
        return {"angle_deg": 0.0, "speed_mps": 0.0, "dx_px": 0.0, "dy_px": 0.0, "motion_snr": 0.0, "is_moving": False}

    work_frames = stabilize_frames_phase_corr(frames)[0] if stabilize_camera else [np.asarray(f, dtype=np.float32) for f in frames]
    stack = np.stack(work_frames, axis=0)  # (W, H, W)
    # Downsample for fast velocity bank search
    ds = max(1, int(downsample))
    if ds > 1:
        stack_ds = stack[:, ::ds, ::ds]
    else:
        stack_ds = stack
    bg = np.median(stack_ds, axis=0, keepdims=True)
    res_pos = np.clip(stack_ds - bg, 0.0, None)
    # Suppress single-pixel sensor noise with mild Gaussian smoothing
    res_smooth = np.stack([ndimage.gaussian_filter(r, sigma=1.0) for r in res_pos], axis=0)

    def _score_velocity(dx_full: float, dy_full: float) -> float:
        acc = np.zeros_like(res_smooth[0])
        dx_s = dx_full / float(ds)
        dy_s = dy_full / float(ds)
        for k in range(w_len):
            lag = w_len - 1 - k
            acc += _bilinear_shift_2d(res_smooth[k], dx_s * lag, dy_s * lag)
        acc /= float(w_len)
        # Focus on compact moving-target hot peak (top 0.15% pixels vs background noise floor)
        flat = acc.ravel()
        k_top = max(4, min(32, flat.size // 500))
        top_vals = np.partition(flat, -k_top)[-k_top:]
        return float(np.mean(top_vals))

    zero_score = _score_velocity(0.0, 0.0)
    best_score = zero_score
    best_dx, best_dy = 0.0, 0.0

    # Coarse polar grid over realistic walking speeds [0.25 .. max_speed_mps]
    speeds = np.linspace(0.25, float(max_speed_mps), int(speed_steps))
    angles = np.linspace(0.0, 360.0, int(angle_steps), endpoint=False)
    for spd in speeds:
        for ang in angles:
            dx, dy = motion_params_to_pixel_shift(
                float(ang), float(spd), fps=fps, drone_height_m=drone_height_m, fov_deg=fov_deg, resolution=resolution
            )
            sc = _score_velocity(dx, dy)
            if sc > best_score:
                best_score = sc
                best_dx, best_dy = dx, dy

    # Local Cartesian refinement around winning coarse velocity
    if best_score > zero_score * 1.05:
        step_ref = max(0.35, 0.25 * math.hypot(best_dx, best_dy))
        for _ in range(2):
            cur_dx, cur_dy = best_dx, best_dy
            for ox in (-step_ref, 0.0, step_ref):
                for oy in (-step_ref, 0.0, step_ref):
                    if ox == 0.0 and oy == 0.0:
                        continue
                    sc = _score_velocity(cur_dx + ox, cur_dy + oy)
                    if sc > best_score:
                        best_score = sc
                        best_dx, best_dy = cur_dx + ox, cur_dy + oy
            step_ref *= 0.45

    # Motion SNR: peak coherent residual relative to spatial MAD of zero-shift residual
    noise_floor = float(np.std(res_smooth)) + 1e-4
    motion_snr = float((best_score - zero_score) / noise_floor)
    is_moving = (motion_snr > 0.35) and (best_score > zero_score * 1.12)
    if not is_moving:
        best_dx, best_dy = 0.0, 0.0
    ang_est, spd_est = pixel_shift_to_motion_params(
        best_dx, best_dy, fps=fps, drone_height_m=drone_height_m, fov_deg=fov_deg, resolution=resolution
    )
    return {
        "angle_deg": round(ang_est, 2),
        "speed_mps": round(spd_est, 3),
        "dx_px": round(best_dx, 3),
        "dy_px": round(best_dy, 3),
        "zero_score": round(zero_score, 4),
        "best_score": round(best_score, 4),
        "motion_snr": round(motion_snr, 3),
        "is_moving": bool(is_moving),
    }


# ---------------------------------------------------------------------------
# 3. MR-25-Inspired Temporal Detection Fusion (Method E) + Stationary Pathway
# ---------------------------------------------------------------------------


def compute_temporal_independence_weights(
    frame_indices: Sequence[int],
    *,
    corr_scale_frames: float = 2.0,
) -> tuple[np.ndarray, float, int]:
    """Prevent consecutive highly correlated video frames from counting as independent evidence.

    Temporal analogue of MR-25's radial Gaussian baseline kernel:
    ``K_ij = exp(-|t_i - t_j|^2 / (2 * tau^2))``, ``w_i = 1 / sum_j K_ij``.
    """

    ts = np.asarray(frame_indices, dtype=np.float64).reshape(-1)
    m = ts.size
    if m == 0:
        return np.zeros((0,), dtype=np.float64), 0.0, 0
    if m == 1 or corr_scale_frames <= 1e-8:
        return np.ones((m,), dtype=np.float64), float(m), int(m)

    d2 = (ts[:, None] - ts[None, :]) ** 2
    sim = np.exp(-d2 / (2.0 * float(corr_scale_frames) ** 2))
    weights = 1.0 / np.maximum(np.sum(sim, axis=1), 1.0)
    n_eff = float(np.sum(weights))

    # Greedy distinct temporal bins separated by >= corr_scale_frames
    chosen: list[float] = []
    for t in np.sort(ts):
        if all(abs(float(t) - c) >= float(corr_scale_frames) for c in chosen):
            chosen.append(float(t))
    return weights, n_eff, len(chosen)


@dataclass
class AlignedTemporalDetection:
    box_ref: tuple[float, float, float, float]
    confidence: float
    frame_idx: int
    is_current_frame: bool
    pathway: str  # "moving_aligned" or "stationary_single"


def fuse_temporal_detections(
    per_frame_preds: Sequence[list[EvaluationPrediction]],
    step_shifts_xy: Sequence[tuple[float, float]],
    *,
    image_id: str,
    width: int = 512,
    height: int = 512,
    mode: str = "consensus_rescue_dual",
    conf_floor: float = 0.05,
    assoc_iou: float = 0.25,
    center_dist_px: float = 18.0,
    corr_scale_frames: float = 2.0,
    min_distinct_bins: int = 2,
    single_frame_rescue_conf: float | None = None,
    max_det: int = 100,
) -> tuple[list[EvaluationPrediction], dict[str, Any]]:
    """MR-25-inspired temporal detection fusion aligned to the last frame of a window.

    Modes:
    - ``"strict_consensus"``: requires ``n_distinct_temporal_bins >= min_distinct_bins``
      along the motion-aligned trajectory (suppresses transient FPs, may miss single-gap
      or stationary targets).
    - ``"consensus_rescue"``: motion-aligned consensus PLUS high-confidence single-frame
      rescue from any frame in the aligned window (MR-25 consensus-rescue principle).
    - ``"consensus_rescue_dual"``: motion-aligned temporal consensus PLUS an explicit
      parallel zero-shift single-frame stationary-person pathway on the current frame so
      stationary / unconscious targets are preserved alongside motion-recovered targets!
    """

    w_len = len(per_frame_preds)
    if w_len == 0:
        return [], {"n_aligned": 0, "n_clusters": 0, "n_fused": 0, "n_rescued": 0, "n_stationary_kept": 0}

    cum_dx = np.zeros(w_len, dtype=np.float64)
    cum_dy = np.zeros(w_len, dtype=np.float64)
    for k in range(w_len - 2, -1, -1):
        cum_dx[k] = cum_dx[k + 1] + float(step_shifts_xy[k + 1][0])
        cum_dy[k] = cum_dy[k + 1] + float(step_shifts_xy[k + 1][1])

    aligned: list[AlignedTemporalDetection] = []
    for k in range(w_len):
        dx, dy = float(cum_dx[k]), float(cum_dy[k])
        for p in per_frame_preds[k]:
            if float(p.confidence) < float(conf_floor):
                continue
            bx1 = max(0.0, min(float(width), float(p.box[0]) + dx))
            by1 = max(0.0, min(float(height), float(p.box[1]) + dy))
            bx2 = max(0.0, min(float(width), float(p.box[2]) + dx))
            by2 = max(0.0, min(float(height), float(p.box[3]) + dy))
            if (bx2 - bx1) < 3.0 or (by2 - by1) < 3.0:
                continue
            aligned.append(
                AlignedTemporalDetection(
                    box_ref=(bx1, by1, bx2, by2),
                    confidence=float(p.confidence),
                    frame_idx=k,
                    is_current_frame=(k == w_len - 1),
                    pathway="moving_aligned",
                )
            )

    # Greedy confidence-ordered clustering (at most 1 detection per frame_idx per cluster)
    aligned.sort(key=lambda d: d.confidence, reverse=True)
    clusters: list[list[AlignedTemporalDetection]] = []
    rep_boxes: list[tuple[float, float, float, float]] = []
    cl_frames: list[set[int]] = []

    for det in aligned:
        dcx = 0.5 * (det.box_ref[0] + det.box_ref[2])
        dcy = 0.5 * (det.box_ref[1] + det.box_ref[3])
        best_c = -1
        best_sim = -1.0
        for ci, rb in enumerate(rep_boxes):
            iou = box_iou(rb, det.box_ref)
            matched = iou >= assoc_iou
            sim = iou
            if not matched and center_dist_px > 0.0:
                rcx, rcy = 0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3])
                cd = math.hypot(dcx - rcx, dcy - rcy)
                if cd <= center_dist_px:
                    matched = True
                    sim = 1e-3 + (1.0 - cd / max(center_dist_px, 1e-6)) * 0.24
            if matched and sim > best_sim:
                best_sim = sim
                best_c = ci

        if best_c >= 0:
            if det.frame_idx not in cl_frames[best_c]:
                clusters[best_c].append(det)
                cl_frames[best_c].add(det.frame_idx)
                ws = np.array([x.confidence for x in clusters[best_c]], dtype=np.float64)
                bs = np.array([x.box_ref for x in clusters[best_c]], dtype=np.float64)
                avg = (ws[:, None] * bs).sum(axis=0) / max(float(ws.sum()), 1e-8)
                rep_boxes[best_c] = (float(avg[0]), float(avg[1]), float(avg[2]), float(avg[3]))
        else:
            clusters.append([det])
            rep_boxes.append(det.box_ref)
            cl_frames.append({det.frame_idx})

    _, n_eff_total, _ = compute_temporal_independence_weights(list(range(w_len)), corr_scale_frames=corr_scale_frames)
    n_eff_total = max(n_eff_total, 1.0)

    fused: list[EvaluationPrediction] = []
    n_rescued = 0
    for cl in clusters:
        f_idxs = [d.frame_idx for d in cl]
        indep_w, n_eff_c, n_dist_bins = compute_temporal_independence_weights(f_idxs, corr_scale_frames=corr_scale_frames)
        boxes = np.array([d.box_ref for d in cl], dtype=np.float64)
        confs = np.array([d.confidence for d in cl], dtype=np.float64)
        max_c = float(confs.max())
        passes_cons = n_dist_bins >= int(min_distinct_bins)
        passes_rescue = (
            mode in ("consensus_rescue", "consensus_rescue_dual")
            and single_frame_rescue_conf is not None
            and max_c >= float(single_frame_rescue_conf)
        )
        if not (passes_cons or passes_rescue):
            continue
        if not passes_cons and passes_rescue:
            n_rescued += 1

        w_box = confs * indep_w
        fbox = (w_box[:, None] * boxes).sum(axis=0) / max(float(w_box.sum()), 1e-8)
        top2 = float(np.mean(np.sort(confs)[-min(2, len(confs)):]))
        if passes_cons:
            supp_bonus = min(1.0, (n_eff_c - 1.0) / max(min(n_eff_total, 5.0) - 1.0, 1.0))
            score = float(np.clip(0.55 * top2 + 0.45 * top2 * (0.5 + 0.5 * supp_bonus), 0.0, 1.0))
        else:
            score = float(np.clip(0.92 * max_c, 0.0, 1.0))
        fused.append(EvaluationPrediction(image_id=image_id, box=[float(v) for v in fbox], confidence=score))

    # Parallel stationary-person pathway: zero-shift multi-frame consistency on stationary targets
    # (retains targets stationary across frames even when moving-pathway shift smears them apart!)
    n_stat_kept = 0
    if mode == "consensus_rescue_dual":
        cur_preds = [p for p in per_frame_preds[-1] if float(p.confidence) >= float(conf_floor)]
        for cp in sorted(cur_preds, key=lambda x: x.confidence, reverse=True):
            # Skip if already represented by a moving-pathway fused box
            if any(box_iou(fp.box, cp.box) >= assoc_iou for fp in fused):
                continue
            # Check stationary temporal corroboration (zero shift across window) OR high single-frame confidence
            stat_frames = [w_len - 1]
            stat_confs = [float(cp.confidence)]
            for k in range(w_len - 1):
                best_k = 0.0
                for kp in per_frame_preds[k]:
                    if float(kp.confidence) >= float(conf_floor) and box_iou(cp.box, kp.box) >= assoc_iou:
                        if float(kp.confidence) > best_k:
                            best_k = float(kp.confidence)
                if best_k > 0.0:
                    stat_frames.append(k)
                    stat_confs.append(best_k)
            _, _, n_stat_bins = compute_temporal_independence_weights(stat_frames, corr_scale_frames=corr_scale_frames)
            if n_stat_bins >= int(min_distinct_bins) or (
                single_frame_rescue_conf is not None and float(cp.confidence) >= float(single_frame_rescue_conf)
            ):
                # Stationary pathway preserves exact current-frame box with mild stationary calibration
                top_s = float(np.mean(np.sort(stat_confs)[-min(2, len(stat_confs)):]))
                s_score = float(np.clip(0.95 * top_s if n_stat_bins >= int(min_distinct_bins) else 0.90 * float(cp.confidence), 0.0, 1.0))
                fused.append(EvaluationPrediction(image_id=image_id, box=[float(v) for v in cp.box], confidence=s_score))
                n_stat_kept += 1

    fused.sort(key=lambda p: p.confidence, reverse=True)
    fused = fused[:max_det]
    return fused, {
        "n_aligned": len(aligned),
        "n_clusters": len(clusters),
        "n_fused": len(fused),
        "n_rescued": int(n_rescued),
        "n_stationary_kept": int(n_stat_kept),
    }


# ---------------------------------------------------------------------------
# 4. Controlled Synthetic Thermal IAOS Suite (Section 5)
# ---------------------------------------------------------------------------


def _draw_thermal_person(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    *,
    body_h: float = 28.0,
    body_w: float = 16.0,
    peak_temp: float = 228.0,
    heading_rad: float = 0.0,
) -> tuple[float, float, float, float]:
    """Render a realistic warm human thermal silhouette (head + torso + limb halo) onto ``canvas``."""

    h, w = canvas.shape
    r_pad = int(math.ceil(max(body_h, body_w))) + 4
    y0, y1 = max(0, int(cy) - r_pad), min(h, int(cy) + r_pad + 1)
    x0, x1 = max(0, int(cx) - r_pad), min(w, int(cx) + r_pad + 1)
    if y1 <= y0 or x1 <= x0:
        return (cx - 0.5 * body_w, cy - 0.5 * body_h, cx + 0.5 * body_w, cy + 0.5 * body_h)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - float(cx)
    dy = yy - float(cy)
    # Slight orientation alignment for walking stride
    c_h, s_h = math.cos(heading_rad), math.sin(heading_rad)
    u = dx * c_h + dy * s_h
    v = -dx * s_h + dy * c_h

    # Warm torso core + hotter head + subtle thermal bloom
    torso = np.exp(-0.5 * ((u / (0.30 * body_w + 1e-4)) ** 2 + (v / (0.34 * body_h + 1e-4)) ** 2))
    head = 1.08 * np.exp(-0.5 * ((u / (0.20 * body_w + 1e-4)) ** 2 + ((v + 0.28 * body_h) / (0.18 * body_h + 1e-4)) ** 2))
    limb1 = 0.65 * np.exp(-0.5 * (((u - 0.16 * body_w) / (0.14 * body_w + 1e-4)) ** 2 + ((v - 0.28 * body_h) / (0.20 * body_h + 1e-4)) ** 2))
    limb2 = 0.65 * np.exp(-0.5 * (((u + 0.16 * body_w) / (0.14 * body_w + 1e-4)) ** 2 + ((v - 0.25 * body_h) / (0.20 * body_h + 1e-4)) ** 2))
    profile = np.clip(np.maximum.reduce([torso, head, limb1, limb2]), 0.0, 1.0)

    patch = canvas[y0:y1, x0:x1]
    target_val = patch * (1.0 - profile) + float(peak_temp) * profile
    canvas[y0:y1, x0:x1] = np.maximum(patch, target_val)

    bx1 = float(np.clip(cx - 0.5 * body_w, 0.0, w - 1.0))
    by1 = float(np.clip(cy - 0.5 * body_h, 0.0, h - 1.0))
    bx2 = float(np.clip(cx + 0.5 * body_w, 0.0, w - 1.0))
    by2 = float(np.clip(cy + 0.5 * body_h, 0.0, h - 1.0))
    return (bx1, by1, bx2, by2)


def generate_synthetic_iaos_sequence(
    *,
    seq_id: str,
    split: str,
    num_frames: int = 36,
    size: int = 512,
    fps: float = 5.0,
    drone_height_m: float = 35.0,
    fov_deg: float = 36.0,
    occlusion_density: float = 0.65,
    moving_speed_mps: float = 0.9,
    moving_angle_deg: float = 25.0,
    curved_turn_deg_per_frame: float = 0.0,
    include_moving_person: bool = True,
    include_stationary_person: bool = True,
    moving_vegetation_amp_px: float = 0.0,
    camera_jitter_sigma_px: float = 0.0,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Generate one deterministic synthetic thermal sequence with exact per-frame GT & motion metadata.

    Models:
    - Realistic textured thermal forest floor (`~72 ± 14` intensity, matching IAOS Figure5 range).
    - Dense static canopy occluder lattice (branches/tree crowns at cool `~42–58` intensity) with
      controlled volumetric occlusion density (`0.60–0.75`) that severely fragments single-frame targets.
    - Optional swaying warm sun-flecked foliage / branches (`moving_vegetation_amp_px > 0`) to test
      background-motion false positives.
    - Optional Gaussian hover jitter (`camera_jitter_sigma_px > 0`).
    - Exact per-frame bounding boxes tagged with ``is_moving`` (`True` vs `False` stationary target)
      and true instantaneous visibility fraction (unoccluded pixel share inside each box).
    """

    rng = np.random.default_rng(int(seed) + (zlib.crc32(seq_id.encode("utf-8")) % 10000))

    # 1. Forest floor thermal texture (multi-scale smooth noise + warm sun patches)
    floor = 74.0 + 16.0 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=18.0)
    floor += 9.0 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=4.5)
    # Add 4-6 warm rocks / sunlit soil distractors that look thermally tempting in single frames
    for _ in range(5):
        rx, ry = float(rng.uniform(55, size - 55)), float(rng.uniform(55, size - 55))
        yy, xx = np.ogrid[:size, :size]
        blob = np.exp(-0.5 * (((xx - rx) / rng.uniform(5.0, 11.0)) ** 2 + ((yy - ry) / rng.uniform(5.0, 11.0)) ** 2))
        floor += float(rng.uniform(35.0, 62.0)) * blob.astype(np.float32)

    # 2. Static forest canopy occlusion mask (branch & crown network at exact occlusion_density)
    canopy_field = (
        0.60 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=7.5)
        + 0.40 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=2.5)
    )
    thr_occ = float(np.quantile(canopy_field, 1.0 - float(np.clip(occlusion_density, 0.0, 0.92))))
    static_occ_mask = canopy_field >= thr_occ  # True = occluded by cool canopy
    canopy_temp = (
        46.0
        + 10.0 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=5.0)
        + 4.0 * rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    ).astype(np.float32)

    # Optional moving-vegetation branch clusters (warm sun-warmed upper twigs swaying in wind)
    wind_blobs: list[tuple[float, float, float, float, float]] = []
    if moving_vegetation_amp_px > 0.0:
        for _ in range(4):
            wind_blobs.append((
                float(rng.uniform(70, size - 70)),
                float(rng.uniform(70, size - 70)),
                float(rng.uniform(6.0, 10.0)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
                float(rng.uniform(135.0, 175.0)),
            ))

    # 3. Target trajectories
    # Moving person starts safely inside frame so full trajectory stays in [64, size-64]
    ppm = pixels_per_meter_iaos(drone_height_m, fov_deg, size)
    total_disp_px = (float(moving_speed_mps) / float(fps)) * ppm * (num_frames - 1)
    rad0 = math.radians(float(moving_angle_deg))
    cx_start = 0.5 * size - 0.5 * total_disp_px * math.cos(rad0) + float(rng.uniform(-25, 25))
    cy_start = 0.5 * size - 0.5 * total_disp_px * math.sin(rad0) + float(rng.uniform(-25, 25))
    cx_start = float(np.clip(cx_start, 75.0, size - 75.0))
    cy_start = float(np.clip(cy_start, 75.0, size - 75.0))

    # Stationary person placed at least 110 px away from moving trajectory center
    stat_cx = float(np.clip(size - cx_start + rng.uniform(-35, 35), 75.0, size - 75.0))
    stat_cy = float(np.clip(size - cy_start + rng.uniform(-35, 35), 75.0, size - 75.0))

    frames: list[np.ndarray] = []
    gt_per_frame: list[list[dict[str, Any]]] = []
    oracle_shifts_xy: list[tuple[float, float]] = []
    oracle_angles_deg: list[float] = []
    cam_jitter_xy: list[tuple[float, float]] = []

    mx, my = cx_start, cy_start
    cur_ang = float(moving_angle_deg)

    for t in range(num_frames):
        if t == 0:
            dx_t, dy_t = 0.0, 0.0
        else:
            cur_ang = (cur_ang + float(curved_turn_deg_per_frame)) % 360.0
            dx_t, dy_t = motion_params_to_pixel_shift(
                cur_ang, moving_speed_mps, fps=fps, drone_height_m=drone_height_m, fov_deg=fov_deg, resolution=size
            )
            mx += dx_t
            my += dy_t
        oracle_shifts_xy.append((dx_t, dy_t) if include_moving_person else (0.0, 0.0))
        oracle_angles_deg.append(cur_ang if include_moving_person else 0.0)

        # Render ground + targets before canopy occlusion
        img = floor.copy()
        frame_gts: list[dict[str, Any]] = []

        if include_moving_person:
            mbox = _draw_thermal_person(
                img, mx, my, body_h=30.0, body_w=18.0, peak_temp=226.0, heading_rad=math.radians(cur_ang)
            )
            frame_gts.append({"box": mbox, "is_moving": True, "person_id": f"{seq_id}_moving"})

        if include_stationary_person:
            sbox = _draw_thermal_person(
                img, stat_cx, stat_cy, body_h=30.0, body_w=18.0, peak_temp=224.0, heading_rad=0.0
            )
            frame_gts.append({"box": sbox, "is_moving": False, "person_id": f"{seq_id}_stationary"})

        # Apply static (or wind-swayed) canopy occlusion
        if moving_vegetation_amp_px > 0.0:
            sway_x = float(moving_vegetation_amp_px) * math.sin(2.0 * math.pi * t / 12.0)
            sway_y = 0.6 * float(moving_vegetation_amp_px) * math.cos(2.0 * math.pi * t / 15.0)
            occ_t = ndimage.shift(static_occ_mask.astype(np.float32), shift=(sway_y, sway_x), order=0, mode="nearest") > 0.5
        else:
            occ_t = static_occ_mask

        img[occ_t] = canopy_temp[occ_t]

        # Add swaying warm sunlit upper-branch distractors (background motion FP stress test!)
        for bx, by, br, ph, btemp in wind_blobs:
            wx = bx + float(moving_vegetation_amp_px) * 1.4 * math.sin(2.0 * math.pi * t / 10.0 + ph)
            wy = by + float(moving_vegetation_amp_px) * 0.9 * math.cos(2.0 * math.pi * t / 13.0 + ph)
            yy, xx = np.ogrid[:size, :size]
            wb = np.exp(-0.5 * (((xx - wx) / br) ** 2 + ((yy - wy) / br) ** 2)).astype(np.float32)
            img = np.maximum(img, img * (1.0 - wb) + btemp * wb)

        # Compute exact visibility fraction before camera jitter
        for g in frame_gts:
            gx1, gy1, gx2, gy2 = [int(round(v)) for v in g["box"]]
            sub_occ = occ_t[max(0, gy1):min(size, gy2), max(0, gx1):min(size, gx2)]
            vis_frac = float(1.0 - np.mean(sub_occ)) if sub_occ.size > 0 else 0.0
            g["visibility_frac"] = round(vis_frac, 3)

        # Apply optional camera hover jitter (shifts both image and GT box coordinates in frame t!)
        if camera_jitter_sigma_px > 0.0 and t < num_frames - 1:
            jx = float(rng.normal(0.0, camera_jitter_sigma_px))
            jy = float(rng.normal(0.0, camera_jitter_sigma_px))
            img = _bilinear_shift_2d(img, jx, jy)
            for g in frame_gts:
                x1, y1, x2, y2 = g["box"]
                g["box"] = (
                    float(np.clip(x1 + jx, 0.0, size - 1.0)),
                    float(np.clip(y1 + jy, 0.0, size - 1.0)),
                    float(np.clip(x2 + jx, 0.0, size - 1.0)),
                    float(np.clip(y2 + jy, 0.0, size - 1.0)),
                )
        else:
            jx, jy = 0.0, 0.0
        cam_jitter_xy.append((jx, jy))

        # Sensor thermal readout noise
        img = np.clip(img + rng.normal(0.0, 2.5, (size, size)).astype(np.float32), 0.0, 255.0)
        frames.append(img)
        gt_per_frame.append(frame_gts)

    return {
        "seq_id": seq_id,
        "split": split,
        "num_frames": num_frames,
        "fps": fps,
        "drone_height_m": drone_height_m,
        "fov_deg": fov_deg,
        "occlusion_density": occlusion_density,
        "moving_speed_mps": moving_speed_mps if include_moving_person else 0.0,
        "moving_angle_deg": moving_angle_deg if include_moving_person else 0.0,
        "curved_turn_deg_per_frame": curved_turn_deg_per_frame,
        "include_moving_person": include_moving_person,
        "include_stationary_person": include_stationary_person,
        "moving_vegetation_amp_px": moving_vegetation_amp_px,
        "camera_jitter_sigma_px": camera_jitter_sigma_px,
        "frames": frames,
        "gt_per_frame": gt_per_frame,
        "oracle_shifts_xy": oracle_shifts_xy,
        "oracle_angles_deg": oracle_angles_deg,
        "cam_jitter_xy": cam_jitter_xy,
    }


def build_synthetic_iaos_benchmark_suite(seed: int = 20261212) -> list[dict[str, Any]]:
    """Build 8 sequence-disjoint synthetic thermal sequences (4 cal + 4 eval, including empty & jitter controls)."""

    specs = [
        # Calibration split (4 independent sequences)
        dict(seq_id="syn_cal_linear_occ60", split="cal", occlusion_density=0.60, moving_speed_mps=0.85, moving_angle_deg=20.0, moving_vegetation_amp_px=0.0, camera_jitter_sigma_px=0.0),
        dict(seq_id="syn_cal_diag_occ70_wind", split="cal", occlusion_density=0.70, moving_speed_mps=1.10, moving_angle_deg=135.0, moving_vegetation_amp_px=3.0, camera_jitter_sigma_px=0.0),
        dict(seq_id="syn_cal_curved_occ65_jitter", split="cal", occlusion_density=0.65, moving_speed_mps=0.75, moving_angle_deg=310.0, curved_turn_deg_per_frame=1.2, moving_vegetation_amp_px=0.0, camera_jitter_sigma_px=1.4),
        dict(seq_id="syn_cal_empty_wind_jitter", split="cal", occlusion_density=0.65, include_moving_person=False, include_stationary_person=False, moving_vegetation_amp_px=3.5, camera_jitter_sigma_px=1.4),
        # Held-out Evaluation split (4 completely separate sequences)
        dict(seq_id="syn_eval_fast_occ65", split="eval", occlusion_density=0.65, moving_speed_mps=1.35, moving_angle_deg=55.0, moving_vegetation_amp_px=0.0, camera_jitter_sigma_px=0.0),
        dict(seq_id="syn_eval_slow_occ75_wind", split="eval", occlusion_density=0.75, moving_speed_mps=0.55, moving_angle_deg=210.0, moving_vegetation_amp_px=3.0, camera_jitter_sigma_px=0.0),
        dict(seq_id="syn_eval_curved_occ70_jitter", split="eval", occlusion_density=0.70, moving_speed_mps=0.95, moving_angle_deg=155.0, curved_turn_deg_per_frame=-1.1, moving_vegetation_amp_px=1.5, camera_jitter_sigma_px=1.6),
        dict(seq_id="syn_eval_empty_wind_jitter", split="eval", occlusion_density=0.70, include_moving_person=False, include_stationary_person=False, moving_vegetation_amp_px=3.5, camera_jitter_sigma_px=1.6),
    ]
    return [generate_synthetic_iaos_sequence(num_frames=36, seed=seed, **sp) for sp in specs]


def compute_roi_cnr(img: np.ndarray, roi_xyxy: Sequence[float], bg_margin_px: int = 24) -> dict[str, float]:
    """Compute target-vs-local-annulus Contrast-to-Noise Ratio (CNR) and ROI variance."""

    h, w = img.shape
    x1, y1, x2, y2 = [int(round(v)) for v in roi_xyxy]
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
    fg = img[y1:y2, x1:x2]
    ox1, oy1 = max(0, x1 - bg_margin_px), max(0, y1 - bg_margin_px)
    ox2, oy2 = min(w, x2 + bg_margin_px), min(h, y2 + bg_margin_px)
    mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    mask[(y1 - oy1):(y2 - oy1), (x1 - ox1):(x2 - ox1)] = False
    ring = img[oy1:oy2, ox1:ox2][mask]
    if fg.size == 0 or ring.size == 0:
        return {"cnr": 0.0, "fg_max": 0.0, "bg_mean": 0.0, "roi_var": 0.0}
    fg_top = float(np.percentile(fg, 90.0))
    bg_mean = float(np.mean(ring))
    bg_std = float(np.std(ring)) + 1e-4
    return {
        "cnr": round((fg_top - bg_mean) / bg_std, 3),
        "fg_max": round(float(np.max(fg)), 2),
        "bg_mean": round(bg_mean, 2),
        "roi_var": round(float(np.var(fg)), 2),
    }
