"""MR-26: Small-Target Adaptive Post-Processing and Inference HPO for DinoUNetInspired.

Provides:
1. Hard protected-TEST split isolation guards (`assert_mr26_split_allowed`).
2. Single-pass connected-component extraction with full shape, local-contrast,
   native/model-input bounding-box area, and mask-area diagnostics (`extract_components_with_stats`).
3. Adaptive post-processing filters A–G:
   - A: Canonical fixed-area baseline (per checkpoint)
   - B: Controlled within-checkpoint fixed-area ablation (`1, 4, 8, 16, 24, 32, 48, 64, 96`)
   - C: Resolution-normalized minimum area (`area_frac` scaled cleanly across image sizes)
   - D: Confidence-dependent component-area filtering (two-tier small-target high-conf gate)
   - E: Component-shape and local-contrast-aware filtering (preserves compact tiny peaks)
   - F: Multi-view-supported small-component rescue via MR-25 geometric consensus
   - G: Temporal-supported small-component rescue via MR-20B ByteTrack-inspired tracker
        (strictly separating detector-supported `observed_only` vs. Kalman-extrapolated states
        and preserving stationary targets without requiring motion)
4. Six-category small-target failure decomposition distinguishing missing activation, low mask
   probability, min-area filtering, confidence filtering, combined area+confidence filtering,
   and poor bounding-box conversion.
5. Explicit native-image & model-input size-group SAR evaluation and calibration-only HPO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction, evaluate_sar_detection_suite
from .mr20b_tracking import TrackObservation, run_tracker_on_sequence
from .mr25_multiview_fusion import fuse_projected_detections, project_multiview_detections

FIXED_AREA_GRID: tuple[int, ...] = (1, 4, 8, 16, 24, 32, 48, 64, 96)
ALLOWED_NON_TEST_SPLITS = frozenset({
    "calibration", "calibration100", "val", "val600",
    "calibration200", "development200",
    "aos_train", "aos_valid", "aos_train_valid",
    "syn_cal", "syn_eval",
    "real_iaos_unannotated_roi",
})
FORBIDDEN_SPLIT_TOKENS = ("test1376", "protected_test", "airesq", "aos_test", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f9", "f11")


def assert_mr26_split_allowed(split_name: str) -> None:
    """Hard split-isolation guard blocking any protected TEST partition."""

    s = split_name.strip().lower()
    if s in ALLOWED_NON_TEST_SPLITS:
        return
    if "test" in s or any(tok == s for tok in FORBIDDEN_SPLIT_TOKENS):
        raise ValueError(f"Protected TEST partition refused in MR-26: {split_name!r}")
    raise ValueError(f"Unrecognized non-whitelisted split in MR-26: {split_name!r}")


@dataclass(frozen=True)
class ComponentCandidate:
    """Rich connected-component candidate extracted at a fixed mask threshold."""

    image_id: Any
    box: tuple[float, float, float, float]  # native image coords [x1, y1, x2, y2]
    mask_area_input_px: int                 # exact connected-component pixels in (H, W) prob map
    mask_area_frac: float                   # mask_area_input_px / (H * W)
    box_area_input_px: float                # bounding box area in (H, W) prob map
    box_area_native_px: float               # bounding box area in (src_w, src_h) image
    input_h: int
    input_w: int
    source_w: int
    source_h: int
    score_mean: float
    score_p90: float
    score_max: float
    local_contrast: float                   # score_mean - mean(2px exterior ring)
    fill_ratio: float                       # mask_area_input_px / max(box_area_input_px, 1)
    aspect_ratio: float                     # max(bw/bh, bh/bw) in model-input grid

    def score(self, aggregation: str) -> float:
        if aggregation == "mean":
            return self.score_mean
        if aggregation == "p90":
            return self.score_p90
        if aggregation == "max":
            return self.score_max
        raise ValueError(f"Unsupported score aggregation: {aggregation!r}")


def extract_components_with_stats(
    probabilities: np.ndarray,
    *,
    image_id: Any,
    source_size: tuple[int, int],
    mask_threshold: float,
    ring_radius: int = 2,
) -> list[ComponentCandidate]:
    """Single-pass extraction of ALL 8-connected components (`area >= 1`) with rich statistics."""

    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim != 2 or not np.isfinite(probs).all():
        raise ValueError(f"Expected finite 2D probability map, got shape={probs.shape}")
    h, w = probs.shape
    src_w, src_h = int(source_size[0]), int(source_size[1])
    binary = probs >= float(mask_threshold)
    if not np.any(binary):
        return []

    labeled, n_comp = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.int8))
    if n_comp == 0:
        return []

    scale_x = float(src_w) / float(w)
    scale_y = float(src_h) / float(h)
    hw = float(h * w)
    slices = ndimage.find_objects(labeled)
    ring_struct = np.ones((2 * ring_radius + 1, 2 * ring_radius + 1), dtype=bool)
    out: list[ComponentCandidate] = []

    for label_idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        r0, r1 = int(slc[0].start), int(slc[0].stop)
        c0, c1 = int(slc[1].start), int(slc[1].stop)
        sub_mask = labeled[r0:r1, c0:c1] == label_idx
        area = int(sub_mask.sum())
        if area <= 0:
            continue

        vals = probs[r0:r1, c0:c1][sub_mask]
        s_mean = float(vals.mean())
        s_p90 = float(np.percentile(vals, 90.0))
        s_max = float(vals.max())

        # Local contrast against 2-px exterior ring around the component
        pr0, pr1 = max(0, r0 - ring_radius), min(h, r1 + ring_radius)
        pc0, pc1 = max(0, c0 - ring_radius), min(w, c1 + ring_radius)
        pad_mask = labeled[pr0:pr1, pc0:pc1] == label_idx
        dil = ndimage.binary_dilation(pad_mask, structure=ring_struct)
        ring = dil & (~pad_mask)
        if np.any(ring):
            ring_mean = float(probs[pr0:pr1, pc0:pc1][ring].mean())
        else:
            ring_mean = 0.0
        local_contrast = max(0.0, s_mean - ring_mean)

        bw_in = float(c1 - c0)
        bh_in = float(r1 - r0)
        box_area_in = max(1.0, bw_in * bh_in)
        fill = float(area) / box_area_in
        aspect = max(bw_in / max(bh_in, 1.0), bh_in / max(bw_in, 1.0))

        x1 = max(0.0, c0 * scale_x)
        y1 = max(0.0, r0 * scale_y)
        x2 = min(float(src_w), c1 * scale_x)
        y2 = min(float(src_h), r1 * scale_y)
        box_area_nat = max(0.0, (x2 - x1) * (y2 - y1))

        out.append(ComponentCandidate(
            image_id=image_id,
            box=(x1, y1, x2, y2),
            mask_area_input_px=area,
            mask_area_frac=float(area) / hw,
            box_area_input_px=box_area_in,
            box_area_native_px=box_area_nat,
            input_h=h,
            input_w=w,
            source_w=src_w,
            source_h=src_h,
            score_mean=s_mean,
            score_p90=s_p90,
            score_max=s_max,
            local_contrast=local_contrast,
            fill_ratio=fill,
            aspect_ratio=aspect,
        ))
    return out


# ---------------------------------------------------------------------------
# Adaptive Filtering Methods A–E (Single-Frame Component Filtering)
# ---------------------------------------------------------------------------


def filter_candidates_to_predictions(
    candidates: Sequence[ComponentCandidate],
    *,
    method: str,
    score_aggregation: str = "p90",
    min_area: int = 64,
    score_threshold: float = 0.0,
    # Method C: resolution-normalized minimum area
    min_area_frac: float = 64.0 / (256.0 * 320.0),
    native_scale_reference_area: float = 640.0 * 512.0,
    # Method D: confidence-dependent component-area filtering
    small_min_area: int = 8,
    small_score_threshold: float = 0.96,
    # Method E: shape & local-contrast-aware filtering
    min_local_contrast: float = 0.25,
    max_aspect_ratio: float = 4.5,
    min_fill_ratio: float = 0.20,
    apply_score_cutoff: bool = True,
) -> list[EvaluationPrediction]:
    """Apply filtering method A–E to extracted candidates, returning ranked `EvaluationPrediction` list.

    When ``apply_score_cutoff=False`` (for ranked AP / FROC curves), the geometric/area/shape/
    confidence-tier structure is preserved without truncating surviving candidates below
    ``score_threshold`` (for Method D, small-tier components still require ``small_score_threshold``
    relative to the baseline tier so ranked FROC accurately reflects Method D's gating!).
    """

    kept: list[EvaluationPrediction] = []
    for c in candidates:
        sc = c.score(score_aggregation)
        area = c.mask_area_input_px

        if method in ("A_fixed_baseline", "B_fixed_area"):
            if area < int(min_area):
                continue
            if apply_score_cutoff and sc < float(score_threshold):
                continue

        elif method == "C_res_normalized":
            # Scale minimum area by input grid size AND native-to-reference pixel ratio so
            # physical ground footprint remains consistent across 640x512 vs 512x512 imagery.
            nat_ratio = float(c.source_w * c.source_h) / max(float(native_scale_reference_area), 1.0)
            eff_min = max(1, int(round(float(min_area_frac) * float(c.input_h * c.input_w) / max(math.sqrt(nat_ratio), 0.5))))
            if area < eff_min:
                continue
            if apply_score_cutoff and sc < float(score_threshold):
                continue

        elif method == "D_conf_dependent_area":
            in_base = area >= int(min_area) and (not apply_score_cutoff or sc >= float(score_threshold))
            in_small = (int(small_min_area) <= area < int(min_area)) and (sc >= float(small_score_threshold))
            if not (in_base or in_small):
                continue

        elif method == "E_shape_contrast_aware":
            if area < int(small_min_area):
                continue
            # Small components (< min_area) must pass local contrast + non-streak aspect + confidence;
            # full-size components (>= min_area) only need mild contrast & aspect sanity so valid
            # fragmented/occluded people are never dropped!
            if area < int(min_area):
                if c.local_contrast < float(min_local_contrast) or c.aspect_ratio > float(max_aspect_ratio):
                    continue
                if c.fill_ratio < float(min_fill_ratio) and area >= 12:
                    continue
                if sc < float(small_score_threshold):
                    continue
            else:
                if c.aspect_ratio > float(max_aspect_ratio) * 1.35:
                    continue
                if apply_score_cutoff and sc < float(score_threshold):
                    continue
        else:
            raise ValueError(f"Unsupported single-frame filtering method: {method!r}")

        kept.append(EvaluationPrediction(image_id=c.image_id, box=list(c.box), confidence=float(sc)))

    kept.sort(key=lambda p: p.confidence, reverse=True)
    return kept


# ---------------------------------------------------------------------------
# Methods F & G: Multi-View (MR-25) & Temporal (MR-20B) Small-Component Rescue
# ---------------------------------------------------------------------------


def run_multiview_small_component_rescue(
    per_view_candidates: dict[int, Sequence[ComponentCandidate]],
    *,
    K: np.ndarray,
    extrinsics_m3x4: np.ndarray,
    ref_idx: int,
    distance_d: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
    image_id: Any,
    score_aggregation: str,
    base_min_area: int,
    rescue_min_area: int,
    base_score_thr: float,
    small_score_floor: float = 0.35,
    min_distinct_views: int = 2,
    single_view_rescue_conf: float | None = 0.90,
) -> list[EvaluationPrediction]:
    """Method F: Recover rejected small components (`rescue_min_area <= area < base_min_area`)
    only when independently corroborated across `>= min_distinct_views` calibrated views via MR-25,
    while preserving high-confidence baseline single-view detections!
    """

    v_indices = sorted(per_view_candidates.keys())
    per_view_preds: dict[int, list[EvaluationPrediction]] = {}
    for vi in v_indices:
        vp: list[EvaluationPrediction] = []
        for c in per_view_candidates[vi]:
            sc = c.score(score_aggregation)
            if c.mask_area_input_px >= int(base_min_area):
                vp.append(EvaluationPrediction(image_id=c.image_id, box=list(c.box), confidence=float(sc)))
            elif c.mask_area_input_px >= int(rescue_min_area) and sc >= float(small_score_floor):
                # Cap small-component solo score strictly below single_view_rescue_conf so a tiny
                # single-view speck can NEVER bypass multi-view consensus on its own!
                cap = float(single_view_rescue_conf - 1e-3) if single_view_rescue_conf is not None else 0.89
                vp.append(EvaluationPrediction(image_id=c.image_id, box=list(c.box), confidence=min(float(sc), cap)))
        per_view_preds[vi] = vp

    proj = project_multiview_detections(
        per_view_preds,
        v_indices,
        extrinsics_m3x4,
        ref_idx,
        K,
        distance_d=float(distance_d),
        tilt_x_deg=float(tilt_x_deg),
        tilt_y_deg=float(tilt_y_deg),
        projection_mode="center_scale",
        source_conf_floor=min(float(small_score_floor), float(base_score_thr), 0.15),
    )
    fused, _ = fuse_projected_detections(
        proj,
        image_id=image_id,
        method="F_mv_consensus",
        all_view_indices=v_indices,
        extrinsics_m3x4=extrinsics_m3x4,
        ref_index=ref_idx,
        K=K,
        distance_d=float(distance_d),
        assoc_iou=0.20,
        center_dist_px=20.0,
        baseline_length_scale=1.5,
        min_distinct_views=int(min_distinct_views),
        single_view_rescue_conf=single_view_rescue_conf,
    )
    return fused


def run_temporal_small_component_rescue(
    per_frame_candidates: Sequence[Sequence[ComponentCandidate]],
    *,
    image_ids: Sequence[str],
    score_aggregation: str,
    base_min_area: int,
    rescue_min_area: int,
    base_score_thr: float,
    small_score_floor: float = 0.35,
    min_hits: int = 2,
    max_age: int = 4,
    img_w: int = 512,
    img_h: int = 512,
) -> tuple[list[list[TrackObservation]], dict[str, list[EvaluationPrediction]]]:
    """Method G: Temporal-supported small-component rescue via MR-20B ByteTrack-inspired tracker.

    - Baseline components (`area >= base_min_area` and `score >= base_score_thr`) enter Stage 1
      and remain eligible for immediate/confirmed tracks (preserving stationary & solo high-conf targets).
    - Rejected small components (`rescue_min_area <= area < base_min_area` and `score >= small_score_floor`)
      enter Stage 2 (re-attaching to confirmed tracks) OR confirm only if consistent across `min_hits >= 2`
      adjacent frames — NEVER counting Kalman-only extrapolated (`is_observed=False`) positions as
      detector-supported observations!
    """

    # Stage A: High-conf baseline stream + Stage B: Small-component temporal confirmation stream
    combined_per_frame: list[list[EvaluationPrediction]] = []
    small_only_per_frame: list[list[EvaluationPrediction]] = []
    for t, cands in enumerate(per_frame_candidates):
        iid = image_ids[t]
        fl: list[EvaluationPrediction] = []
        sl: list[EvaluationPrediction] = []
        for c in cands:
            sc = c.score(score_aggregation)
            if c.mask_area_input_px >= int(base_min_area):
                fl.append(EvaluationPrediction(iid, list(c.box), float(sc)))
            elif c.mask_area_input_px >= int(rescue_min_area) and sc >= float(small_score_floor):
                # Map into ByteTrack Stage-2 band [low_thr, high_thr) so single-frame noise
                # cannot spontaneously confirm a track, while consistent multi-frame small blobs
                # are captured via the dedicated min_hits>=2 temporal confirmation tracklet!
                fl.append(EvaluationPrediction(iid, list(c.box), min(float(sc), float(base_score_thr) - 1e-4)))
                sl.append(EvaluationPrediction(iid, list(c.box), float(sc)))
        combined_per_frame.append(fl)
        small_only_per_frame.append(sl)

    # 1. Baseline-anchored ByteTrack-inspired tracker (allows min_hits=1 for high-conf baseline + Stage-2 small rescue)
    obs_main = run_tracker_on_sequence(
        per_frame_dets=combined_per_frame,
        image_ids=image_ids,
        tracker_type="T3_bytetrack_inspired",
        high_thr=float(base_score_thr),
        low_thr=float(small_score_floor),
        max_center_dist_px=28.0,
        min_iou=0.05,
        min_hits=1,
        max_age=int(max_age),
        img_w=img_w,
        img_h=img_h,
    )
    # 2. Dedicated multi-frame confirmation for persistent small targets (stationary OR slow moving!)
    #    Requires >= min_hits consecutive/adjacent observations before emitting any small-only target!
    obs_small = run_tracker_on_sequence(
        per_frame_dets=small_only_per_frame,
        image_ids=image_ids,
        tracker_type="T1_kalman_center",
        high_thr=float(small_score_floor),
        low_thr=float(small_score_floor),
        max_center_dist_px=22.0,
        min_iou=0.0,
        min_hits=max(2, int(min_hits)),
        max_age=int(max_age),
        img_w=img_w,
        img_h=img_h,
    )

    merged_tracks: list[list[TrackObservation]] = []
    observed_only_by_id: dict[str, list[EvaluationPrediction]] = {}
    for t, iid in enumerate(image_ids):
        frame_obs: list[TrackObservation] = list(obs_main[t])
        # Add confirmed detector-supported small-target observations that do not duplicate main tracks
        for sob in obs_small[t]:
            if not sob.is_observed:
                continue
            if any(box_iou(sob.box, mob.box) >= 0.25 for mob in frame_obs if mob.is_observed):
                continue
            frame_obs.append(TrackObservation(
                frame_idx=sob.frame_idx,
                image_id=sob.image_id,
                track_id=10000 + sob.track_id,
                box=list(sob.box),
                confidence=float(sob.confidence),
                is_observed=True,
            ))
        merged_tracks.append(frame_obs)
        # Strictly observed-only predictions (is_observed=True ONLY — zero Kalman extrapolation!)
        observed_only_by_id[iid] = sorted(
            [EvaluationPrediction(iid, list(ob.box), float(ob.confidence)) for ob in frame_obs if ob.is_observed],
            key=lambda p: p.confidence,
            reverse=True,
        )
    return merged_tracks, observed_only_by_id


# ---------------------------------------------------------------------------
# Six-Stage Small-Target Failure Decomposition & Explicit Size-Group Metrics
# ---------------------------------------------------------------------------


def gt_size_buckets(box: Sequence[float], *, source_w: int, source_h: int, input_w: int = 320, input_h: int = 256) -> dict[str, str]:
    """Assign explicit native-image AND model-input size groups to a GT bounding box."""

    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    nat_area = bw * bh
    nat_side = math.sqrt(max(nat_area, 0.0))
    if nat_side < 16.0:
        nat_grp = "native_tiny_<16px"
    elif nat_side < 32.0:
        nat_grp = "native_small_16_32px"
    elif nat_side < 64.0:
        nat_grp = "native_medium_32_64px"
    else:
        nat_grp = "native_large_>=64px"

    sx = float(input_w) / max(float(source_w), 1.0)
    sy = float(input_h) / max(float(source_h), 1.0)
    in_area = (bw * sx) * (bh * sy)
    if in_area < 32.0:
        in_grp = "input_tiny_<32px2"
    elif in_area < 128.0:
        in_grp = "input_small_32_128px2"
    elif in_area < 512.0:
        in_grp = "input_medium_128_512px2"
    else:
        in_grp = "input_large_>=512px2"

    return {
        "native_group": nat_grp,
        "input_group": in_grp,
        "is_coco_small": "yes" if nat_area < (32.0 * 32.0) else "no",
        "native_area_px": round(nat_area, 1),
        "input_box_area_px": round(in_area, 1),
    }


def decompose_small_target_failures(
    *,
    gt_by_image: dict[Any, list[EvaluationGroundTruth]],
    probs_by_image: dict[Any, np.ndarray],
    source_size_by_image: dict[Any, tuple[int, int]],
    candidates_by_image: dict[Any, Sequence[ComponentCandidate]],
    mask_threshold: float,
    min_area: int,
    score_aggregation: str,
    score_threshold: float,
    iou_threshold: float = 0.25,
) -> dict[str, Any]:
    """Classify every GT box into detected vs. 6 mutually exclusive failure mechanisms."""

    counts = {
        "total_gt": 0,
        "detected": 0,
        "missing_activation": 0,
        "low_mask_prob": 0,
        "filtered_by_min_area": 0,
        "filtered_by_score_thr": 0,
        "filtered_by_area_and_score": 0,
        "poor_box_conversion": 0,
    }
    small_counts = dict(counts)

    for iid, gts in gt_by_image.items():
        if not gts:
            continue
        probs = probs_by_image[iid]
        h, w = probs.shape
        src_w, src_h = source_size_by_image[iid]
        sx, sy = float(w) / max(float(src_w), 1.0), float(h) / max(float(src_h), 1.0)
        cands = list(candidates_by_image.get(iid, ()))

        retained = [
            c for c in cands
            if c.mask_area_input_px >= int(min_area) and c.score(score_aggregation) >= float(score_threshold)
        ]

        # One-to-one greedy matching on retained detections (sorted by score)
        retained_sorted = sorted(retained, key=lambda c: c.score(score_aggregation), reverse=True)
        matched_gt: set[int] = set()
        for c in retained_sorted:
            best_gi, best_iou = -1, 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                v = box_iou(c.box, g.box)
                if v >= float(iou_threshold) and v > best_iou:
                    best_iou, best_gi = v, gi
            if best_gi >= 0:
                matched_gt.add(best_gi)

        for gi, g in enumerate(gts):
            bkt = gt_size_buckets(g.box, source_w=src_w, source_h=src_h, input_w=w, input_h=h)
            is_small = (bkt["is_coco_small"] == "yes") or (bkt["input_group"] in ("input_tiny_<32px2", "input_small_32_128px2"))
            counts["total_gt"] += 1
            if is_small:
                small_counts["total_gt"] += 1

            if gi in matched_gt:
                reason = "detected"
            else:
                gx1, gy1, gx2, gy2 = g.box
                ix1 = max(0, min(w - 1, int(math.floor(gx1 * sx))))
                iy1 = max(0, min(h - 1, int(math.floor(gy1 * sy))))
                ix2 = max(ix1 + 1, min(w, int(math.ceil(gx2 * sx))))
                iy2 = max(iy1 + 1, min(h, int(math.ceil(gy2 * sy))))
                peak_p = float(probs[iy1:iy2, ix1:ix2].max())

                # Find any candidate overlapping GT (IoU >= 0.05 or center inside GT)
                def _touches(c: ComponentCandidate) -> bool:
                    if box_iou(c.box, g.box) >= 0.05:
                        return True
                    cx = 0.5 * (c.box[0] + c.box[2])
                    cy = 0.5 * (c.box[1] + c.box[3])
                    return (gx1 <= cx <= gx2) and (gy1 <= cy <= gy2)

                touching_all = [c for c in cands if _touches(c)]
                touching_ret = [c for c in retained if _touches(c)]
                touching_iou = [c for c in cands if box_iou(c.box, g.box) >= float(iou_threshold)]

                if peak_p < 0.10 and not touching_all:
                    reason = "missing_activation"
                elif peak_p < float(mask_threshold) and not touching_all:
                    reason = "low_mask_prob"
                elif touching_ret:
                    reason = "poor_box_conversion"
                elif touching_iou:
                    # Prefer the highest-scoring IoU-matching candidate to pinpoint exact gate
                    best_c = max(touching_iou, key=lambda c: c.score(score_aggregation))
                    pass_area = best_c.mask_area_input_px >= int(min_area)
                    pass_score = best_c.score(score_aggregation) >= float(score_threshold)
                    if (not pass_area) and pass_score:
                        reason = "filtered_by_min_area"
                    elif pass_area and (not pass_score):
                        reason = "filtered_by_score_thr"
                    else:
                        reason = "filtered_by_area_and_score"
                elif touching_all:
                    best_c = max(touching_all, key=lambda c: c.score(score_aggregation))
                    pass_area = best_c.mask_area_input_px >= int(min_area)
                    pass_score = best_c.score(score_aggregation) >= float(score_threshold)
                    if (not pass_area) and pass_score:
                        reason = "filtered_by_min_area"
                    elif pass_area and (not pass_score):
                        reason = "filtered_by_score_thr"
                    elif (not pass_area) and (not pass_score):
                        reason = "filtered_by_area_and_score"
                    else:
                        reason = "poor_box_conversion"
                else:
                    reason = "low_mask_prob"

            counts[reason] += 1
            if is_small:
                small_counts[reason] += 1

    return {"all_gt": counts, "small_gt": small_counts}


def evaluate_predictions_with_size_and_visibility(
    *,
    ground_truth: Sequence[EvaluationGroundTruth],
    predictions_operating: Sequence[EvaluationPrediction],
    predictions_ranked: Sequence[EvaluationPrediction],
    image_ids: Sequence[Any],
    source_size_by_image: dict[Any, tuple[int, int]],
    visibility_by_ann_id: dict[int, int] | None = None,
    empty_image_ids: set[Any] | None = None,
    input_size: tuple[int, int] = (256, 320),
) -> dict[str, Any]:
    """Run canonical SAR evaluation suite plus native/input size-group & visibility20/40 recall."""

    # Operating-point metrics on already-filtered operating predictions (`conf >= 0.001`)
    sar_op = evaluate_sar_detection_suite(ground_truth, predictions_operating, image_ids, confidence_threshold=0.001)
    # Ranked AP / FROC on unthresholded ranked predictions
    sar_rk = evaluate_sar_detection_suite(ground_truth, predictions_ranked, image_ids, confidence_threshold=0.001)

    # Per-GT matched status at IoU 0.25 and 0.50 (independent 1:1 greedy by confidence)
    by_img_gt: dict[Any, list[EvaluationGroundTruth]] = {}
    for g in ground_truth:
        by_img_gt.setdefault(g.image_id, []).append(g)
    by_img_pr: dict[Any, list[EvaluationPrediction]] = {}
    for p in predictions_operating:
        by_img_pr.setdefault(p.image_id, []).append(p)

    def _matched_ann_ids(iou_thr: float) -> set[int]:
        hit: set[int] = set()
        for iid, gts in by_img_gt.items():
            prs = sorted(by_img_pr.get(iid, []), key=lambda p: p.confidence, reverse=True)
            used: set[int] = set()
            for p in prs:
                bgi, biou = -1, 0.0
                for gi, g in enumerate(gts):
                    if gi in used:
                        continue
                    v = box_iou(p.box, g.box)
                    if v >= iou_thr and v > biou:
                        biou, bgi = v, gi
                if bgi >= 0:
                    used.add(bgi)
                    hit.add(int(gts[bgi].annotation_id))
        return hit

    hit25 = _matched_ann_ids(0.25)
    hit50 = _matched_ann_ids(0.50)

    # Size-group & visibility recall breakdown
    grp_tot: dict[str, int] = {}
    grp_h25: dict[str, int] = {}
    grp_h50: dict[str, int] = {}
    vis_tot: dict[int, int] = {}
    vis_h25: dict[int, int] = {}
    vis_h50: dict[int, int] = {}

    for g in ground_truth:
        sw, sh = source_size_by_image[g.image_id]
        bkt = gt_size_buckets(g.box, source_w=sw, source_h=sh, input_w=input_size[1], input_h=input_size[0])
        keys = [bkt["native_group"], bkt["input_group"]]
        if bkt["is_coco_small"] == "yes":
            keys.append("coco_small_<32x32")
        for k in keys:
            grp_tot[k] = grp_tot.get(k, 0) + 1
            if int(g.annotation_id) in hit25:
                grp_h25[k] = grp_h25.get(k, 0) + 1
            if int(g.annotation_id) in hit50:
                grp_h50[k] = grp_h50.get(k, 0) + 1
        if visibility_by_ann_id is not None and int(g.annotation_id) in visibility_by_ann_id:
            vl = int(visibility_by_ann_id[int(g.annotation_id)])
            vis_tot[vl] = vis_tot.get(vl, 0) + 1
            if int(g.annotation_id) in hit25:
                vis_h25[vl] = vis_h25.get(vl, 0) + 1
            if int(g.annotation_id) in hit50:
                vis_h50[vl] = vis_h50.get(vl, 0) + 1

    def _ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    empty_fp = None
    if empty_image_ids:
        ef = sum(len(by_img_pr.get(eid, [])) for eid in empty_image_ids)
        empty_fp = round(ef / len(empty_image_ids), 4)

    op25 = sar_op["operating_by_iou"]["iou25"]
    op50 = sar_op["operating_by_iou"]["iou50"]
    f25 = sar_rk["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    f50 = sar_rk["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]

    return {
        "AP": round(float(sar_rk["coco_standard"]["AP"]), 4),
        "AP25": round(float(sar_rk["ap_by_iou"]["AP25"]), 4),
        "AP50": round(float(sar_rk["ap_by_iou"]["AP50"]), 4),
        "AP75": round(float(sar_rk["ap_by_iou"]["AP75"]), 4),
        "R25": round(float(op25["recall"]), 4),
        "P25": round(float(op25["precision"]), 4),
        "F1_25": round(float(op25["f1"]), 4),
        "FP25_img": round(float(op25["fp_per_image"]), 4),
        "R50": round(float(op50["recall"]), 4),
        "P50": round(float(op50["precision"]), 4),
        "F1_50": round(float(op50["f1"]), 4),
        "FP50_img": round(float(op50["fp_per_image"]), 4),
        "FROC25_030": round(float(f25["0.3"]), 4),
        "FROC25_0425": round(float(f25["0.425"]), 4),
        "FROC50_030": round(float(f50["0.3"]), 4),
        "FROC50_0425": round(float(f50["0.425"]), 4),
        "ctr_err25_px": round(float(op25["center_error_px_mean"]), 2) if op25.get("center_error_px_mean") is not None else None,
        "area_ratio25": round(float(op25["area_ratio_median"]), 3) if op25.get("area_ratio_median") is not None else None,
        "tiny_R25": _ratio(grp_h25.get("native_tiny_<16px", 0), grp_tot.get("native_tiny_<16px", 0)),
        "small_R25": _ratio(grp_h25.get("coco_small_<32x32", 0), grp_tot.get("coco_small_<32x32", 0)),
        "small_R50": _ratio(grp_h50.get("coco_small_<32x32", 0), grp_tot.get("coco_small_<32x32", 0)),
        "in_tiny_R25": _ratio(grp_h25.get("input_tiny_<32px2", 0), grp_tot.get("input_tiny_<32px2", 0)),
        "in_small_R25": _ratio(grp_h25.get("input_small_32_128px2", 0), grp_tot.get("input_small_32_128px2", 0)),
        "R20_iou25": _ratio(vis_h25.get(20, 0), vis_tot.get(20, 0)),
        "R40_iou25": _ratio(vis_h25.get(40, 0), vis_tot.get(40, 0)),
        "R20_iou50": _ratio(vis_h50.get(20, 0), vis_tot.get(20, 0)),
        "R40_iou50": _ratio(vis_h50.get(40, 0), vis_tot.get(40, 0)),
        "empty_FP_img": empty_fp,
        "tp25": int(op25["tp"]),
        "fp25": int(op25["fp"]),
    }
