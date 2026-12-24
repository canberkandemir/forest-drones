"""Statistical validation, multiplicity correction, and calibration stability utilities.

Provides exact, reproducible statistical primitives for Stage 11.9:
  - Exact Holm-Bonferroni step-down multiplicity correction.
  - Paired bootstrap CIs with Cohen's d_z, win/tie/loss counts, and exact
    two-sided sign-flip permutation p-values for small sample sizes (n <= 12).
  - Multi-seed descriptive statistics with exact 95% Student-t CI half-widths.
  - Calibration-set bootstrap stability analysis measuring hyperparameter
    selection entropy and P(min_area < 64) under fixed FP/image budgets.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Any, Callable, Sequence

import numpy as np

# Exact two-sided Student-t 97.5th percentile quantiles (df = 1..30) for 95% CIs.
_T_CRIT_975: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}


def t_critical_975(df: int) -> float:
    """Return the exact two-sided 95% Student-t critical value (normal approx for df > 30)."""
    if df < 1:
        return float("nan")
    if df in _T_CRIT_975:
        return _T_CRIT_975[df]
    return 1.959964


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply exact Holm-Bonferroni step-down adjustment preserving input order.

    Given m raw p-values sorted ascending as p_(1) <= ... <= p_(m), the adjusted
    p-value at rank k (1-indexed) is:
        p_holm_(k) = min(1.0, max_{j <= k} ((m - j + 1) * p_(j))).
    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: float(pair[1]))
    adjusted_sorted: list[float] = []
    running_max = 0.0
    for rank0, (_orig_idx, p_raw) in enumerate(indexed):
        p_val = float(p_raw)
        if math.isnan(p_val):
            raise ValueError("NaN p-value passed to holm_bonferroni_adjust")
        p_clamped = min(1.0, max(0.0, p_val))
        scaled = (m - rank0) * p_clamped
        running_max = max(running_max, scaled)
        adjusted_sorted.append(min(1.0, running_max))
    out = [0.0] * m
    for (orig_idx, _), adj in zip(indexed, adjusted_sorted):
        out[orig_idx] = float(adj)
    return out


def exact_signflip_pvalue(diffs: np.ndarray) -> float | None:
    """Exact two-sided paired sign-flip permutation p-value for n <= 12.

    Returns None when n > 12 (where 2^n > 4096 exact enumerations is unnecessary
    compared to bootstrap resampling). For n = 6 with all strictly positive
    differences, returns 2 / 64 = 0.03125.
    """
    n = int(diffs.size)
    if n == 0 or n > 12:
        return None
    obs_abs = abs(float(np.mean(diffs)))
    if obs_abs == 0.0:
        return 1.0
    total = 1 << n
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        perm_abs = abs(float(np.dot(diffs, signs)) / n)
        if perm_abs >= obs_abs - 1e-12:
            extreme += 1
    return float(extreme / total)


def paired_bootstrap_with_effect_size(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 5000,
    seed: int = 20261210,
    unit_label: str = "image",
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute paired bootstrap CI, Cohen's d_z, win/tie/loss, and exact p-values."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}")
    n = int(a.size)
    if n == 0:
        raise ValueError("Empty paired sample")

    diffs = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diffs))
    if n >= 2:
        sd_diff = float(np.std(diffs, ddof=1))
        cohens_dz = float(mean_diff / sd_diff) if sd_diff > tol else 0.0
    else:
        sd_diff = 0.0
        cohens_dz = 0.0

    wins_a = int(np.sum(diffs > tol))
    wins_b = int(np.sum(diffs < -tol))
    ties = int(n - wins_a - wins_b)

    rng = np.random.default_rng(seed)
    if sd_diff <= tol and abs(mean_diff) <= tol:
        ci_low = 0.0
        ci_high = 0.0
        p_boot = 1.0
    else:
        # Chunk resampling to keep peak memory tiny even for large B and n.
        chunk_size = 500
        boot_means = np.empty(n_resamples, dtype=np.float64)
        for i0 in range(0, n_resamples, chunk_size):
            m = min(chunk_size, n_resamples - i0)
            idx = rng.integers(0, n, size=(m, n))
            boot_means[i0 : i0 + m] = np.mean(diffs[idx], axis=1)
        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))
        p_le = (float(np.sum(boot_means <= 0.0)) + 1.0) / (n_resamples + 1.0)
        p_ge = (float(np.sum(boot_means >= 0.0)) + 1.0) / (n_resamples + 1.0)
        p_boot = min(1.0, 2.0 * min(p_le, p_ge))

    p_exact = exact_signflip_pvalue(diffs)
    return {
        "unit": unit_label,
        "n_units": n,
        "val_a": mean_a,
        "val_b": mean_b,
        "diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "sd_diff": sd_diff,
        "cohens_dz": cohens_dz,
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
        "p_raw": p_boot,
        "p_exact_signflip": p_exact,
        "small_sample_note": (
            f"n={n} exact min 2-sided sign-flip p={2.0 / (2 ** n):.5f}" if n <= 10 else ""
        ),
    }


def apply_family_holm_correction(
    rows: list[dict[str, Any]],
    *,
    family_key: str = "family",
    p_key: str = "p_raw",
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Group rows by comparison family and attach Holm-Bonferroni adjusted p-values."""
    groups: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        fam = str(row.get(family_key, "default"))
        groups.setdefault(fam, []).append(idx)

    for _fam, indices in groups.items():
        raw_ps = [float(rows[i][p_key]) for i in indices]
        adj_ps = holm_bonferroni_adjust(raw_ps)
        for i, p_raw, p_adj in zip(indices, raw_ps, adj_ps):
            rows[i]["p_holm"] = round(p_adj, 6)
            rows[i]["family_size"] = len(indices)
            rows[i]["sig_raw_05"] = bool(p_raw < alpha)
            rows[i]["sig_holm_05"] = bool(p_adj < alpha)
    return rows


def summarize_multiseed_runs(values: Sequence[float]) -> dict[str, float]:
    """Summarize multi-seed metric realizations with exact 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Expected non-empty 1D sequence")
    n = int(arr.size)
    mean = float(np.mean(arr))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if n >= 2:
        sd = float(np.std(arr, ddof=1))
        se = sd / math.sqrt(n)
        t_half = t_critical_975(n - 1) * se
        cv_pct = (sd / abs(mean) * 100.0) if abs(mean) > 1e-12 else 0.0
    else:
        sd = 0.0
        t_half = 0.0
        cv_pct = 0.0
    return {
        "n": float(n),
        "mean": mean,
        "sd": sd,
        "min": min_v,
        "max": max_v,
        "range": max_v - min_v,
        "cv_pct": cv_pct,
        "t95_half_width": t_half,
        "ci_low": mean - t_half,
        "ci_high": mean + t_half,
    }


def _select_best_config_from_totals(
    configs: Sequence[dict[str, Any]],
    tp_totals: np.ndarray,
    fp_totals: np.ndarray,
    n_imgs: int,
    n_gt: int,
    fp_budget: float,
) -> tuple[int, bool]:
    """Mirror Stage 11.6/11.7 calibration selection rule on aggregated TP/FP counts.

    Maximizes recall subject to FP/image <= fp_budget; breaks ties by lower FP/image,
    then larger min_area, higher score_threshold, and higher mask_threshold.
    If no config is feasible, falls back to lowest FP/image (then highest recall).
    """
    best_idx = -1
    best_key: tuple[float, ...] | None = None
    for i, cfg in enumerate(configs):
        fp_img = float(fp_totals[i]) / max(1, n_imgs)
        if fp_img <= fp_budget + 1e-9:
            rec = float(tp_totals[i]) / max(1, n_gt)
            key = (
                rec,
                -fp_img,
                float(cfg["min_area"]),
                float(cfg["score_threshold"]),
                float(cfg["mask_threshold"]),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_idx = i
    if best_idx >= 0:
        return best_idx, True

    # Infeasible fallback: minimize FP/image, then maximize recall.
    fallback_key: tuple[float, ...] | None = None
    for i, cfg in enumerate(configs):
        fp_img = float(fp_totals[i]) / max(1, n_imgs)
        rec = float(tp_totals[i]) / max(1, n_gt)
        key = (-fp_img, rec, float(cfg["min_area"]), float(cfg["score_threshold"]))
        if fallback_key is None or key > fallback_key:
            fallback_key = key
            best_idx = i
    return best_idx, False


def compute_calibration_bootstrap_stability(
    tp_matrix: np.ndarray,
    fp_matrix: np.ndarray,
    gt_counts: np.ndarray,
    grid_configs: Sequence[dict[str, Any]],
    *,
    fp_budget: float = 0.425,
    n_resamples: int = 200,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Bootstrap calibration images to measure HPO configuration selection instability.

    Args:
        tp_matrix: shape (n_configs, n_images) per-image TP counts at IoU 0.50.
        fp_matrix: shape (n_configs, n_images) per-image FP counts at IoU 0.50.
        gt_counts: shape (n_images,) per-image ground-truth person counts.
        grid_configs: list of dicts with keys mask_threshold, min_area, score_aggregation, score_threshold.
        fp_budget: FP/image constraint (default 0.425).
        n_resamples: number of calibration bootstrap draws (default 200).
        seed: deterministic RNG seed.
    """
    tp_m = np.asarray(tp_matrix, dtype=np.float64)
    fp_m = np.asarray(fp_matrix, dtype=np.float64)
    gt_c = np.asarray(gt_counts, dtype=np.float64)
    n_cfg, n_img = tp_m.shape
    if fp_m.shape != (n_cfg, n_img) or gt_c.shape != (n_img,) or len(grid_configs) != n_cfg:
        raise ValueError("Shape mismatch in compute_calibration_bootstrap_stability")

    point_idx, point_feasible = _select_best_config_from_totals(
        grid_configs, tp_m.sum(axis=1), fp_m.sum(axis=1), n_img, int(gt_c.sum()), fp_budget
    )
    point_cfg = dict(grid_configs[point_idx])

    rng = np.random.default_rng(seed)
    area_counter: Counter[int] = Counter()
    cfg_counter: Counter[tuple[float, int, str, float]] = Counter()
    feasible_count = 0
    selected_areas: list[int] = []

    for _ in range(n_resamples):
        weights = np.bincount(rng.integers(0, n_img, size=n_img), minlength=n_img).astype(np.float64)
        tp_tot = tp_m @ weights
        fp_tot = fp_m @ weights
        n_gt_b = int(round(float(gt_c @ weights)))
        sel_idx, feas = _select_best_config_from_totals(
            grid_configs, tp_tot, fp_tot, n_img, max(1, n_gt_b), fp_budget
        )
        if feas:
            feasible_count += 1
        c = grid_configs[sel_idx]
        area = int(c["min_area"])
        selected_areas.append(area)
        area_counter[area] += 1
        key = (
            float(c["mask_threshold"]),
            area,
            str(c["score_aggregation"]),
            float(c["score_threshold"]),
        )
        cfg_counter[key] += 1

    modal_key, modal_cnt = cfg_counter.most_common(1)[0]
    probs = np.asarray([v / n_resamples for v in cfg_counter.values()], dtype=np.float64)
    entropy_bits = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15))))
    n_lt64 = sum(cnt for a, cnt in area_counter.items() if a < 64)
    n_eq64 = area_counter.get(64, 0)
    n_gt64 = sum(cnt for a, cnt in area_counter.items() if a > 64)

    return {
        "n_configs": n_cfg,
        "n_images": n_img,
        "n_resamples": n_resamples,
        "fp_budget": fp_budget,
        "point_cfg": point_cfg,
        "point_feasible": point_feasible,
        "feasible_frac": feasible_count / n_resamples,
        "p_area_lt_64": n_lt64 / n_resamples,
        "p_area_eq_64": n_eq64 / n_resamples,
        "p_area_gt_64": n_gt64 / n_resamples,
        "area_dist": {str(k): round(v / n_resamples, 4) for k, v in sorted(area_counter.items())},
        "mean_selected_area": float(np.mean(selected_areas)),
        "sd_selected_area": float(np.std(selected_areas, ddof=1)) if len(selected_areas) > 1 else 0.0,
        "modal_cfg": f"m{modal_key[0]:.2f}_a{modal_key[1]}_{modal_key[2]}_t{modal_key[3]:.2f}",
        "modal_freq": modal_cnt / n_resamples,
        "unique_cfgs_selected": len(cfg_counter),
        "cfg_entropy_bits": entropy_bits,
    }


def build_tp_fp_matrix_for_grid(
    probs_by_id: dict[int, np.ndarray],
    gt_by_img: dict[int, list[Any]],
    source_sizes: dict[int, tuple[int, int]],
    image_ids: Sequence[int],
    grid_configs: Sequence[dict[str, Any]],
    *,
    extract_fn: Callable[..., list[Any]],
    match_fn: Callable[..., tuple[int, int, int]],
    iou_thr: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-image TP/FP matrices for a calibration grid by grouping shared extraction keys."""
    n_cfg = len(grid_configs)
    n_img = len(image_ids)
    tp_m = np.zeros((n_cfg, n_img), dtype=np.int32)
    fp_m = np.zeros((n_cfg, n_img), dtype=np.int32)
    gt_c = np.asarray([len(gt_by_img.get(int(iid), [])) for iid in image_ids], dtype=np.int32)

    # Group configs sharing (mask_threshold, min_area, score_aggregation) to extract components once.
    groups: dict[tuple[float, int, str], list[tuple[int, float]]] = {}
    for ci, cfg in enumerate(grid_configs):
        gk = (float(cfg["mask_threshold"]), int(cfg["min_area"]), str(cfg["score_aggregation"]))
        groups.setdefault(gk, []).append((ci, float(cfg["score_threshold"])))

    for (m_thr, min_area, agg), cfg_items in groups.items():
        min_score_thr = min(st for _ci, st in cfg_items)
        for ii, iid_raw in enumerate(image_ids):
            iid = int(iid_raw)
            prob = probs_by_id[iid]
            src_sz = source_sizes[iid]
            gts = gt_by_img.get(iid, [])
            preds = extract_fn(
                prob,
                source_size=src_sz,
                mask_threshold=m_thr,
                min_area=min_area,
                score_aggregation=agg,
                score_threshold=min_score_thr,
            )
            for ci, s_thr in cfg_items:
                kept = [p for p in preds if float(p.score) >= s_thr]
                tp, fp, _fn = match_fn(kept, gts, iou_thr=iou_thr)
                tp_m[ci, ii] = tp
                fp_m[ci, ii] = fp
    return tp_m, fp_m, gt_c
