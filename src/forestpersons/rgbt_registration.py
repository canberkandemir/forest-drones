"""Dependency-light RGB-to-thermal registration diagnostics.

Estimators consume image content only. Matrices map visible/RGB ``(x, y)``
coordinates into the thermal reference frame. Annotation diagnostics belong
in the runner and are deliberately excluded from these estimators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import ndimage, signal
from scipy.spatial import cKDTree

EPS = 1e-8


@dataclass
class RegistrationResult:
    method: str
    success: bool
    matrix: np.ndarray
    reason: str = ""
    content_score_before: float | None = None
    content_score_after: float | None = None
    source_points: np.ndarray | None = None
    target_points: np.ndarray | None = None
    match_scores: np.ndarray | None = None


def grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(array, [1.0, 99.0])
    return np.clip((array - lo) / max(float(hi - lo), EPS), 0.0, 1.0)


def structural_image(image: np.ndarray) -> np.ndarray:
    gray = ndimage.gaussian_filter(grayscale(image), 1.0)
    edge = np.hypot(ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0))
    return np.clip(edge / max(float(np.percentile(edge, 99.0)), EPS), 0.0, 1.0).astype(np.float32)


def translation_matrix(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)


def transform_points(points_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    projected = np.column_stack([points, np.ones(len(points))]) @ np.asarray(matrix, dtype=np.float64).T
    denominator = projected[:, 2:3]
    denominator[np.abs(denominator) < EPS] = EPS
    return projected[:, :2] / denominator


def transform_xywh(box: Iterable[float], matrix: np.ndarray) -> list[float]:
    x, y, width, height = map(float, box)
    corners = np.array([[x, y], [x + width, y], [x, y + height], [x + width, y + height]])
    mapped = transform_points(corners, matrix)
    lower, upper = mapped.min(axis=0), mapped.max(axis=0)
    return [float(lower[0]), float(lower[1]), float(upper[0] - lower[0]), float(upper[1] - lower[1])]


def warp_global(image: np.ndarray, matrix: np.ndarray, output_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    scipy_matrix = np.array([[inverse[1, 1], inverse[1, 0]], [inverse[0, 1], inverse[0, 0]]])
    offset = np.array([inverse[1, 2], inverse[0, 2]])

    def apply(channel: np.ndarray, order: int) -> np.ndarray:
        return ndimage.affine_transform(channel, scipy_matrix, offset=offset, output_shape=output_shape, order=order, mode="constant", cval=0.0, prefilter=order > 1)

    array = np.asarray(image)
    warped = apply(array, 1) if array.ndim == 2 else np.stack([apply(array[..., i], 1) for i in range(array.shape[2])], axis=-1)
    valid = apply(np.ones(array.shape[:2], dtype=np.float32), 0) > 0.5
    return warped, valid


def normalized_mutual_information(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None, bins: int = 32) -> float:
    a, b = grayscale(first), grayscale(second)
    valid = np.ones(a.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if int(valid.sum()) < 64:
        return float("nan")
    joint, _, _ = np.histogram2d(a[valid], b[valid], bins=bins, range=((0, 1), (0, 1)))
    probability = joint / max(float(joint.sum()), EPS)

    def entropy(values: np.ndarray) -> float:
        values = values[values > 0]
        return float(-(values * np.log(values)).sum())

    hxy = entropy(probability.ravel())
    return (entropy(probability.sum(axis=1)) + entropy(probability.sum(axis=0))) / max(hxy, EPS)


def edge_ncc(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray | None = None) -> float:
    a, b = structural_image(fixed), structural_image(moving)
    valid = np.ones(a.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if int(valid.sum()) < 64:
        return float("nan")
    av, bv = a[valid], b[valid]
    av, bv = av - av.mean(), bv - bv.mean()
    return float(np.dot(av, bv) / max(float(np.linalg.norm(av) * np.linalg.norm(bv)), EPS))


def content_score(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray | None = None) -> float:
    return 0.5 * normalized_mutual_information(fixed, moving, mask) + 0.5 * edge_ncc(fixed, moving, mask)


def phase_translation(moving: np.ndarray, fixed: np.ndarray, max_shift: int = 40) -> RegistrationResult:
    source, target = structural_image(moving), structural_image(fixed)
    correlation = signal.fftconvolve(target, source[::-1, ::-1], mode="same")
    cy, cx = np.array(correlation.shape) // 2
    window = correlation[max(0, cy - max_shift) : cy + max_shift + 1, max(0, cx - max_shift) : cx + max_shift + 1]
    wy, wx = np.unravel_index(np.argmax(window), window.shape)
    dy, dx = wy - min(max_shift, cy), wx - min(max_shift, cx)
    matrix = translation_matrix(float(dx), float(dy))
    warped, valid = warp_global(moving, matrix, fixed.shape[:2])
    before, after = content_score(fixed, moving), content_score(fixed, warped, valid)
    success = bool(np.isfinite(after) and after > before)
    return RegistrationResult("phase_translation", success, matrix, "" if success else "content score did not improve", before, after)


def mutual_information_translation(moving: np.ndarray, fixed: np.ndarray, max_shift: int = 32, coarse_step: int = 4) -> RegistrationResult:
    before = content_score(fixed, moving)
    best = (-np.inf, 0, 0)
    for dy in range(-max_shift, max_shift + 1, coarse_step):
        for dx in range(-max_shift, max_shift + 1, coarse_step):
            warped, valid = warp_global(moving, translation_matrix(dx, dy), fixed.shape[:2])
            score = normalized_mutual_information(fixed, warped, valid)
            if np.isfinite(score) and score > best[0]:
                best = (score, dx, dy)
    _, center_x, center_y = best
    for dy in range(center_y - coarse_step + 1, center_y + coarse_step):
        for dx in range(center_x - coarse_step + 1, center_x + coarse_step):
            if abs(dx) > max_shift or abs(dy) > max_shift:
                continue
            warped, valid = warp_global(moving, translation_matrix(dx, dy), fixed.shape[:2])
            score = normalized_mutual_information(fixed, warped, valid)
            if np.isfinite(score) and score > best[0]:
                best = (score, dx, dy)
    matrix = translation_matrix(float(best[1]), float(best[2]))
    warped, valid = warp_global(moving, matrix, fixed.shape[:2])
    after = content_score(fixed, warped, valid)
    success = bool(np.isfinite(after) and after > before)
    return RegistrationResult("mutual_information_translation", success, matrix, "" if success else "content score did not improve", before, after)


def _patch_descriptor(image: np.ndarray, x: int, y: int, radius: int) -> np.ndarray | None:
    patch = image[y - radius : y + radius, x - radius : x + radius]
    if patch.shape != (2 * radius, 2 * radius) or float(patch.std()) < 0.025:
        return None
    vector = patch.ravel().astype(np.float64)
    vector -= vector.mean()
    return vector / max(float(np.linalg.norm(vector)), EPS)


def patch_correspondences(moving: np.ndarray, fixed: np.ndarray, stride: int = 16, search_radius: int = 32, patch_radius: int = 8, minimum_score: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source, target = structural_image(moving), structural_image(fixed)
    sources: list[list[float]] = []
    targets: list[list[float]] = []
    scores: list[float] = []
    margin = patch_radius + search_radius
    for ty in range(margin, target.shape[0] - margin + 1, stride):
        for tx in range(margin, target.shape[1] - margin + 1, stride):
            target_descriptor = _patch_descriptor(target, tx, ty, patch_radius)
            if target_descriptor is None:
                continue
            best_score, best_xy = -1.0, None
            for sy in range(ty - search_radius, ty + search_radius + 1, stride // 2):
                for sx in range(tx - search_radius, tx + search_radius + 1, stride // 2):
                    descriptor = _patch_descriptor(source, sx, sy, patch_radius)
                    if descriptor is None:
                        continue
                    score = float(np.dot(target_descriptor, descriptor))
                    if score > best_score:
                        best_score, best_xy = score, (sx, sy)
            if best_xy is not None and best_score >= minimum_score:
                sources.append([float(best_xy[0]), float(best_xy[1])])
                targets.append([float(tx), float(ty)])
                scores.append(best_score)
    return np.asarray(sources), np.asarray(targets), np.asarray(scores)


def feature_translation(moving: np.ndarray, fixed: np.ndarray) -> RegistrationResult:
    source, target, scores = patch_correspondences(moving, fixed)
    if len(source) < 20:
        return RegistrationResult("feature_translation", False, np.eye(3), f"only {len(source)} patch matches")
    offsets = target - source
    median = np.median(offsets, axis=0)
    residual = np.linalg.norm(offsets - median, axis=1)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    inliers = residual <= max(4.0, 2.5 * mad)
    if int(inliers.sum()) < 20:
        return RegistrationResult("feature_translation", False, np.eye(3), f"only {int(inliers.sum())} robust matches")
    dx, dy = np.median(offsets[inliers], axis=0)
    matrix = translation_matrix(float(dx), float(dy))
    warped, valid = warp_global(moving, matrix, fixed.shape[:2])
    before, after = content_score(fixed, moving), content_score(fixed, warped, valid)
    success = bool(after > before)
    return RegistrationResult("feature_translation", success, matrix, "" if success else "content score did not improve", before, after, source[inliers], target[inliers], scores[inliers])


def _fit_affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack([source, np.ones(len(source))])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return np.array([[coefficients[0, 0], coefficients[1, 0], coefficients[2, 0]], [coefficients[0, 1], coefficients[1, 1], coefficients[2, 1]], [0.0, 0.0, 1.0]])


def _fit_homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.extend([[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    matrix = vt[-1].reshape(3, 3)
    return matrix / max(abs(float(matrix[2, 2])), EPS)


def _plausible(matrix: np.ndarray, shape: tuple[int, int], homography: bool) -> bool:
    height, width = shape
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], dtype=float)
    mapped = transform_points(corners, matrix)
    determinant = float(np.linalg.det(matrix[:2, :2]))
    return bool(np.isfinite(mapped).all() and np.max(np.linalg.norm(mapped - corners, axis=1)) <= 80.0 and 0.70 <= determinant <= 1.30 and (not homography or (abs(float(matrix[2, 0])) < 0.002 and abs(float(matrix[2, 1])) < 0.002)))


def robust_global_registration(moving: np.ndarray, fixed: np.ndarray, model: str, seed: int = 20261105) -> RegistrationResult:
    if model not in {"affine", "homography"}:
        raise ValueError(model)
    source, target, scores = patch_correspondences(moving, fixed)
    minimum = 3 if model == "affine" else 4
    method = f"feature_{model}"
    if len(source) < 20:
        return RegistrationResult(method, False, np.eye(3), f"only {len(source)} patch matches")
    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(len(source), dtype=bool)
    fitter = _fit_affine if model == "affine" else _fit_homography
    for _ in range(250):
        chosen = rng.choice(len(source), size=minimum, replace=False)
        try:
            matrix = fitter(source[chosen], target[chosen])
            errors = np.linalg.norm(transform_points(source, matrix) - target, axis=1)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        inliers = errors <= 5.0
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
    if int(best_inliers.sum()) < 20 or float(best_inliers.mean()) < 0.25:
        return RegistrationResult(method, False, np.eye(3), f"RANSAC support {int(best_inliers.sum())}/{len(source)}")
    try:
        matrix = fitter(source[best_inliers], target[best_inliers])
    except np.linalg.LinAlgError:
        return RegistrationResult(method, False, np.eye(3), "singular final fit")
    if not _plausible(matrix, fixed.shape[:2], model == "homography"):
        return RegistrationResult(method, False, np.eye(3), "implausible transform")
    warped, valid = warp_global(moving, matrix, fixed.shape[:2])
    before, after = content_score(fixed, moving), content_score(fixed, warped, valid)
    success = bool(np.isfinite(after) and after > before)
    return RegistrationResult(method, success, matrix, "" if success else "content score did not improve", before, after, source[best_inliers], target[best_inliers], scores[best_inliers])


def local_patch_registration(moving: np.ndarray, fixed: np.ndarray) -> RegistrationResult:
    source, target, scores = patch_correspondences(moving, fixed)
    if len(source) < 30:
        return RegistrationResult("local_patch", False, np.eye(3), f"only {len(source)} patch matches")
    offsets = target - source
    median = np.median(offsets, axis=0)
    keep = np.linalg.norm(offsets - median, axis=1) <= 16.0
    if int(keep.sum()) < 30:
        return RegistrationResult("local_patch", False, np.eye(3), f"only {int(keep.sum())} stable local matches")
    return RegistrationResult("local_patch", True, translation_matrix(*median), "piecewise local mapping; matrix is summary only", source_points=source[keep], target_points=target[keep], match_scores=scores[keep])


def transform_points_local(points_xy: np.ndarray, result: RegistrationResult) -> np.ndarray:
    if result.source_points is None or result.target_points is None:
        return transform_points(points_xy, result.matrix)
    points = np.asarray(points_xy, dtype=float)
    tree = cKDTree(result.source_points)
    _, nearest = tree.query(points, k=1)
    nearest = np.asarray(nearest)[:, None]
    shifts = result.target_points - result.source_points
    return points + np.mean(shifts[nearest], axis=1)


def warp_local(image: np.ndarray, result: RegistrationResult, output_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if result.source_points is None or result.target_points is None:
        return warp_global(image, result.matrix, output_shape)
    height, width = output_shape
    yy, xx = np.mgrid[:height, :width]
    _, nearest = cKDTree(result.target_points).query(np.column_stack([xx.ravel(), yy.ravel()]), k=1)
    shifts = (result.target_points - result.source_points)[nearest].reshape(height, width, 2)
    source_y, source_x = yy - shifts[..., 1], xx - shifts[..., 0]
    valid = (source_x >= 0) & (source_x < image.shape[1]) & (source_y >= 0) & (source_y < image.shape[0])
    array = np.asarray(image)
    warped = ndimage.map_coordinates(array, [source_y, source_x], order=1, mode="constant", cval=0) if array.ndim == 2 else np.stack([ndimage.map_coordinates(array[..., i], [source_y, source_x], order=1, mode="constant", cval=0) for i in range(array.shape[2])], axis=-1)
    return warped, valid


def box_iou_xywh(first: Iterable[float], second: Iterable[float]) -> float:
    ax, ay, aw, ah = map(float, first)
    bx, by, bw, bh = map(float, second)
    intersection = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0.0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0
