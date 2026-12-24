"""Stage 11.12A: DINOvTree-Assisted RGB-Thermal Geometric Multi-View Fusion.

Isolated publication research extension investigating whether forest-fine-tuned
``DINOvTree-B Quebec Trees + DinoUNetInspired`` serves as a complementary RGB
detector and false-positive reduction module alongside the frozen thermal winner
``DINOv3 ViT-S/16 Web + DinoUNetInspired (Phase 16C.7, min_area=64)``.

Hard invariants:
  - Protected TEST splits are strictly blocked via token-boundary regex guards.
  - Thermal winner checkpoints and canonical MR-25 consensus are NEVER modified.
  - Unmatched thermal detections are NEVER dropped by assuming RGB absence = FP
    (strict cross-modal agreement is isolated strictly as a diagnostic control).
  - Both micro-pooled (``a64``: 0.9844) and macro-averaged (``ref``: 0.9750)
    LOSO Recall25 are computed side-by-side from identical per-fold predictions.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .detection import box_iou
from .evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
)
from .mr07_multimodal_fusion import match_cross_modal_detections
from .mr26_adaptive_postproc import extract_components_with_stats
from .segmentation.dino_unet import DinoUNetInspired
from .segmentation.dinovtree_transfer import (
    EXPECTED_QUEBECTREES_SHA256,
    map_dinovtree_backbone_state_to_hf,
)
from .segmentation.statistical_ablation import (
    apply_family_holm_correction,
    paired_bootstrap_with_effect_size,
)
from .segmentation.vitl_dino_unet import get_backbone_spec

POS_SCENES: tuple[str, ...] = ("O1", "O2", "O3", "O4", "O5", "O6")
EMPTY_SCENES: tuple[str, ...] = ("F8", "F10")

_FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = (
    "test1376",
    "protected_test900",
    "airesq",
    "test.json",
    "test",
    "f0",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f9",
    "f11",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_stage11_12a_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard token-boundary guard blocking protected TEST splits and AOS TEST flights.

    Explicitly permits empty non-TEST flights ``F8`` and ``F10`` while blocking
    ``F0-F7``, ``F9``, ``F11``, ``test1376``, ``protected_test900``, ``AIResQ``,
    and ``test.json``.
    """

    haystacks = [str(split_name).lower()]
    if scene is not None:
        haystacks.append(str(scene).lower())
    for text in haystacks:
        for tok in _FORBIDDEN_SPLIT_TOKENS:
            if tok == "test":
                # Allow benign substrings like "non-test" / "nontest"
                cleaned = re.sub(r"\bnon[-_]?test\b", "", text)
                if re.search(r"(?<![a-z0-9])test(?![a-z0-9])", cleaned):
                    raise PermissionError(f"Blocked forbidden TEST split token '{tok}' in '{text}'")
            elif re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text):
                raise PermissionError(f"Blocked forbidden split token '{tok}' in '{text}'")


def load_stage11_4_rgb_dino_unet(
    variant: str,
    *,
    decoder_ckpt_path: Path,
    expected_decoder_sha256_prefix: str,
    dinovtree_ckpt_path: Path | None = None,
    expected_dinovtree_sha256: str = EXPECTED_QUEBECTREES_SHA256,
    device: torch.device,
    local_files_only: bool = True,
) -> tuple[DinoUNetInspired, dict[str, Any]]:
    """Load frozen ViT-B/16 Web or DINOvTree-B QT + Stage 11.4 RGB DinoUNetInspired decoder."""

    from transformers import AutoModel

    if variant not in ("vitb_web", "dinovtree_qt"):
        raise ValueError(f"Unsupported Stage 11.4 RGB variant: {variant}")

    dec_sha = sha256_file(decoder_ckpt_path)
    if not dec_sha.startswith(expected_decoder_sha256_prefix):
        raise ValueError(
            f"Decoder checkpoint SHA-256 mismatch for {variant}: {dec_sha} "
            f"(expected prefix {expected_decoder_sha256_prefix})"
        )

    spec_b = get_backbone_spec("vitb16_lvd1689m")
    bb_hf = AutoModel.from_pretrained(spec_b.model_id, local_files_only=local_files_only)
    map_summary: dict[str, Any] = {}
    dt_sha: str | None = None

    if variant == "dinovtree_qt":
        if dinovtree_ckpt_path is None:
            raise ValueError("dinovtree_ckpt_path is required for variant='dinovtree_qt'")
        dt_sha = sha256_file(dinovtree_ckpt_path)
        if not dt_sha.startswith(expected_dinovtree_sha256[:12]):
            raise ValueError(f"DINOvTree QT SHA-256 mismatch: {dt_sha}")
        dt_state = torch.load(dinovtree_ckpt_path, map_location="cpu", weights_only=False)
        map_info = map_dinovtree_backbone_state_to_hf(
            dt_state, bb_hf, num_layers=12, hidden_size=768, load_into_model=True
        )
        map_summary = {
            "mapped_tensor_count": int(map_info["mapped_tensor_count"]),
            "max_k_bias_abs": float(map_info["max_k_bias_abs"]),
            "missing_non_rope": len(map_info["missing_non_rope"]),
        }

    model = DinoUNetInspired(
        bb_hf,
        hidden_size=768,
        layer_indices=(3, 6, 9, 12),
        image_mean=spec_b.image_mean,
        image_std=spec_b.image_std,
    )
    payload = torch.load(decoder_ckpt_path, map_location="cpu", weights_only=False)
    state = payload["trainable_state"] if isinstance(payload, dict) and "trainable_state" in payload else payload
    model.load_trainable_state_dict(state)
    model.to(device).eval()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    prov = {
        "variant": variant,
        "backbone_model_id": spec_b.model_id,
        "dinovtree_ckpt_sha256": dt_sha,
        "decoder_ckpt_sha256": dec_sha,
        "trainable_params": int(trainable_params),
        "precision": "fp32",
        "image_size": [256, 320],
        **map_summary,
    }
    return model, prov


def infer_rgb_prob_maps_fp32(
    model: DinoUNetInspired,
    items: Sequence[tuple[str, np.ndarray]],
    *,
    device: torch.device,
    cache_npz_path: Path,
    batch_size: int = 8,
    input_size: tuple[int, int] = (256, 320),
) -> tuple[dict[str, np.ndarray], float]:
    """Run exact FP32 RGB inference, cache compressed ``(256, 320)`` probability maps."""

    import time

    if cache_npz_path.is_file():
        with np.load(cache_npz_path, allow_pickle=False) as data:
            keys = [str(k) for k in data["keys"].tolist()]
            probs_arr = data["probs"].astype(np.float32)
            ms_per_img = float(data["ms_per_image"])
        if len(keys) == len(items) and all(k == str(it[0]) for k, it in zip(keys, items)):
            return {k: probs_arr[i] for i, k in enumerate(keys)}, ms_per_img

    h_in, w_in = int(input_size[0]), int(input_size[1])
    keys_out: list[str] = [str(it[0]) for it in items]
    probs_list: list[np.ndarray] = []

    model.eval()
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for i0 in range(0, len(items), batch_size):
        chunk = items[i0 : i0 + batch_size]
        arrs = []
        for _, im_u8 in chunk:
            pil = Image.fromarray(np.asarray(im_u8, dtype=np.uint8)).convert("RGB")
            if pil.size != (w_in, h_in):
                pil = pil.resize((w_in, h_in), Image.Resampling.BILINEAR)
            rgb = np.asarray(pil, dtype=np.float32) / 255.0
            arrs.append(np.transpose(rgb, (2, 0, 1)))
        xb = torch.from_numpy(np.stack(arrs, axis=0)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(xb)
            logits = out["logits"] if isinstance(out, dict) else out
            probs = torch.sigmoid(logits)[:, 0].detach().cpu().numpy().astype(np.float32)
        probs_list.append(probs)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    ms_per_img = (dt * 1000.0) / max(len(items), 1)

    probs_all = np.concatenate(probs_list, axis=0).astype(np.float32)
    cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz_path,
        keys=np.array(keys_out),
        probs=probs_all,
        ms_per_image=np.float32(ms_per_img),
    )
    return {k: probs_all[i] for i, k in enumerate(keys_out)}, float(ms_per_img)


def prob_maps_to_detections(
    prob_maps: Mapping[str, np.ndarray],
    *,
    mask_threshold: float,
    min_area: int = 64,
    score_agg: str = "mean",
    source_size: tuple[int, int] = (512, 512),
    min_conf_floor: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Extract sorted connected-component detection dicts from FP32 probability maps."""

    out: dict[str, list[dict[str, Any]]] = {}
    for img_id, pmap in prob_maps.items():
        cands = extract_components_with_stats(
            pmap,
            image_id=str(img_id),
            source_size=source_size,
            mask_threshold=float(mask_threshold),
        )
        dets: list[dict[str, Any]] = []
        for c in cands:
            if c.mask_area_input_px < int(min_area):
                continue
            if score_agg == "mean":
                sc = float(c.score_mean)
            elif score_agg == "p90":
                sc = float(c.score_p90)
            elif score_agg == "max":
                sc = float(c.score_max)
            else:
                raise ValueError(f"Unsupported score_agg: {score_agg}")
            if sc >= float(min_conf_floor):
                dets.append({"box": [float(v) for v in c.box], "confidence": sc})
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        out[str(img_id)] = dets
    return out


def _roi_rgb_prob_stats(
    prob_map: np.ndarray,
    box_xyxy: Sequence[float],
    source_size: tuple[int, int],
    *,
    pad_frac: float = 0.20,
) -> tuple[float, float]:
    """Return ``(max_prob, mean_prob)`` inside a slightly dilated box ROI on the RGB prob map."""

    w0, h0 = float(source_size[0]), float(source_size[1])
    hp, wp = prob_map.shape[-2], prob_map.shape[-1]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    px, py = bw * pad_frac, bh * pad_frac
    ix1 = max(0, int(math.floor((x1 - px) * wp / w0)))
    iy1 = max(0, int(math.floor((y1 - py) * hp / h0)))
    ix2 = min(wp, max(ix1 + 1, int(math.ceil((x2 + px) * wp / w0))))
    iy2 = min(hp, max(iy1 + 1, int(math.ceil((y2 + py) * hp / h0))))
    roi = prob_map[iy1:iy2, ix1:ix2]
    if roi.size == 0:
        return 0.0, 0.0
    return float(np.max(roi)), float(np.mean(roi))


def _weighted_box(b1: Sequence[float], b2: Sequence[float], w1: float, w2: float) -> list[float]:
    tot = max(float(w1) + float(w2), 1e-8)
    return [(float(w1) * float(b1[k]) + float(w2) * float(b2[k])) / tot for k in range(4)]


def fuse_confidence_refinement_frame(
    th_dets: Sequence[dict[str, Any]],
    rgb_dets: Sequence[dict[str, Any]],
    *,
    mode: str,
    alpha: float = 0.20,
    beta: float = 0.10,
    protect_thr: float = 0.99,
    iou_match: float = 0.15,
    center_tol_px: float = 18.0,
    loc_w_th: float = 1.0,
    rgb_rescue_floor: float | None = None,
    rgb_rescue_scale: float = 0.70,
    rgb_prob_map: np.ndarray | None = None,
    source_size: tuple[int, int] = (512, 512),
    prob_confirm_floor: float = 0.15,
) -> list[dict[str, Any]]:
    """DINOvTree-assisted confidence refinement & conditional clutter suppression.

    Modes:
      - ``I1_pos_confirm_boost``: Positive RGB confirmation boost ONLY on matched
        thermal detections; unmatched thermal detections are 100% preserved.
      - ``I2_cond_clutter_suppress``: Positive confirmation + mild damping
        ``p' = p_th * (1 - beta)`` ONLY on low-confidence unmatched thermal
        candidates (``p_th < protect_thr``); strong thermal detections are
        always preserved untouched regardless of RGB presence.
      - ``I3_rgb_probmap_clutter_aware``: Uses continuous aligned DINOvTree RGB
        FP32 probability map peak inside a dilated thermal ROI for positive
        confirmation and mild borderline-only clutter damping (no hard box cutoff).
    """

    th_list = list(th_dets)
    rgb_list = list(rgb_dets)
    out: list[dict[str, Any]] = []

    if mode == "I3_rgb_probmap_clutter_aware":
        if rgb_prob_map is None:
            raise ValueError("rgb_prob_map is required for I3_rgb_probmap_clutter_aware")
        for td in th_list:
            pt = float(td["confidence"])
            rmax, rmean = _roi_rgb_prob_stats(rgb_prob_map, td["box"], source_size, pad_frac=0.20)
            if rmax >= prob_confirm_floor:
                sc = float(np.clip(pt + alpha * (1.0 - pt) * rmax, 0.0, 1.0))
                src = "both_prob_confirmed"
            elif pt < protect_thr:
                sc = float(np.clip(pt * (1.0 - beta), 0.0, 1.0))
                src = "thermal_prob_damped"
            else:
                sc = pt
                src = "thermal_protected"
            out.append({"box": list(td["box"]), "confidence": sc, "source": src, "rgb_roi_max": rmax, "rgb_roi_mean": rmean})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    matched, un_th, un_rgb = match_cross_modal_detections(
        th_list,
        rgb_list,
        iou_thr=iou_match,
        max_center_dist_px=center_tol_px,
    )
    for i, j, _, _ in matched:
        pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
        box = list(th_list[i]["box"]) if loc_w_th >= 0.999 else _weighted_box(th_list[i]["box"], rgb_list[j]["box"], loc_w_th, 1.0 - loc_w_th)
        sc = float(np.clip(pt + alpha * (1.0 - pt) * pr, 0.0, 1.0))
        out.append({"box": box, "confidence": sc, "source": "both_confirmed", "rgb_conf": pr})

    for i in un_th:
        pt = float(th_list[i]["confidence"])
        if mode == "I1_pos_confirm_boost":
            sc = pt
            src = "thermal_preserved"
        elif mode == "I2_cond_clutter_suppress":
            if pt < protect_thr:
                sc = float(np.clip(pt * (1.0 - beta), 0.0, 1.0))
                src = "thermal_cond_damped"
            else:
                sc = pt
                src = "thermal_protected"
        else:
            raise ValueError(f"Unknown confidence refinement mode: {mode}")
        out.append({"box": list(th_list[i]["box"]), "confidence": sc, "source": src})

    if rgb_rescue_floor is not None:
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            if pr >= float(rgb_rescue_floor):
                out.append({
                    "box": list(rgb_list[j]["box"]),
                    "confidence": float(np.clip(pr * rgb_rescue_scale, 0.0, 0.999)),
                    "source": "rgb_rescue",
                })

    out.sort(key=lambda d: d["confidence"], reverse=True)
    return out


def _score_threshold_on_ids(
    image_ids: Sequence[str],
    gt_by_id: Mapping[str, Sequence[EvaluationGroundTruth]],
    preds_by_id: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    fp_budget: float = 0.425,
    iou_thr: float = 0.25,
) -> dict[str, Any]:
    """Exact atomic threshold selection maximizing recall subject to FP/img <= budget."""

    scored: list[tuple[float, int, int]] = []
    tot_gt = 0
    for iid in image_ids:
        gts = list(gt_by_id.get(iid, []))
        tot_gt += len(gts)
        ev_p = sorted(preds_by_id.get(iid, []), key=lambda p: p.confidence, reverse=True)
        for pred, mgt, _ in _match_predictions_at_iou(gts, ev_p, iou_thr):
            scored.append((float(pred.confidence), 1 if mgt is not None else 0, 0 if mgt is not None else 1))
    scored.sort(key=lambda x: x[0], reverse=True)

    n_img = max(len(image_ids), 1)
    best = (0.0, 0.0, 1.01, 0, 0)  # (recall, -fp_img, thr, tp, fp)
    tp = 0
    fp = 0
    i = 0
    while i < len(scored):
        cur_s = scored[i][0]
        while i < len(scored) and scored[i][0] >= cur_s - 1e-12:
            tp += scored[i][1]
            fp += scored[i][2]
            i += 1
        fp_img = fp / n_img
        if fp_img <= fp_budget + 1e-12:
            rec = tp / max(tot_gt, 1)
            cand = (rec, -fp_img, cur_s, tp, fp)
            if cand > best:
                best = cand
    return {
        "recall": float(best[0]),
        "fp_per_image": float(-best[1]),
        "threshold": float(best[2]),
        "tp": int(best[3]),
        "fp": int(best[4]),
        "feasible_non_trivial": bool(best[2] < 1.005),
    }


def select_dev_fold_fusion_params(
    cal_ids: Sequence[str],
    gt_by_id: Mapping[str, Sequence[EvaluationGroundTruth]],
    th_by_id: Mapping[str, Sequence[dict[str, Any]]],
    rgb_by_id: Mapping[str, Sequence[dict[str, Any]]],
    *,
    mode: str,
    param_grid: Sequence[dict[str, Any]],
    fp_budget: float = 0.425,
    rgb_prob_maps: Mapping[str, np.ndarray] | None = None,
    source_size: tuple[int, int] = (512, 512),
) -> tuple[dict[str, Any], float]:
    """Select bounded fusion parameters strictly on dev-fold IDs (zero held-out leakage)."""

    best_key: tuple[float, float, float, int] | None = None
    best_params: dict[str, Any] = dict(param_grid[0])
    best_thr: float = 1.01

    for idx, params in enumerate(param_grid):
        preds_ev: dict[str, list[EvaluationPrediction]] = {}
        for iid in cal_ids:
            fused = fuse_confidence_refinement_frame(
                th_by_id.get(iid, []),
                rgb_by_id.get(iid, []),
                mode=mode,
                alpha=float(params.get("alpha", 0.20)),
                beta=float(params.get("beta", 0.0)),
                protect_thr=float(params.get("protect_thr", 0.99)),
                loc_w_th=float(params.get("loc_w_th", 1.0)),
                rgb_rescue_floor=params.get("rgb_rescue_floor"),
                rgb_rescue_scale=float(params.get("rgb_rescue_scale", 0.70)),
                rgb_prob_map=(rgb_prob_maps.get(iid) if rgb_prob_maps is not None else None),
                source_size=source_size,
                prob_confirm_floor=float(params.get("prob_confirm_floor", 0.15)),
            )
            preds_ev[iid] = [EvaluationPrediction(iid, list(d["box"]), float(d["confidence"])) for d in fused]
        sel = _score_threshold_on_ids(cal_ids, gt_by_id, preds_ev, fp_budget=fp_budget, iou_thr=0.25)
        # Rank by recall desc, then lower FP/img, then simpler index (deterministic tie-break)
        key = (round(sel["recall"], 6), -round(sel["fp_per_image"], 6), round(sel["threshold"], 6), -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_params = dict(params)
            best_thr = float(sel["threshold"])
    return best_params, best_thr


def _box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _hit_map(
    gts: Sequence[EvaluationGroundTruth],
    preds: Sequence[dict[str, Any]],
    iou_thr: float = 0.25,
) -> tuple[dict[int, float], int]:
    ev_p = [EvaluationPrediction(str(gts[0].image_id) if gts else "", list(d["box"]), float(d["confidence"])) for d in preds]
    ms = _match_predictions_at_iou(list(gts), ev_p, iou_thr)
    hits: dict[int, float] = {}
    fps = 0
    for _, mgt, iou in ms:
        if mgt is not None:
            hits[int(mgt.annotation_id)] = float(iou)
        else:
            fps += 1
    return hits, fps


def evaluate_40vp_dual_loso(
    vp_list: Sequence[Mapping[str, Any]],
    preds_by_vp: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    baseline_op_preds: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    rgb_op_preds: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    fp_budget: float = 0.425,
    preselected_thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate 6-fold LOSO reporting BOTH micro-pooled ``a64`` and macro ``ref`` Recall25."""

    gt_by_vp = {str(v["vp_id"]): list(v["gts"]) for v in vp_list}
    empty_ids = [str(v["vp_id"]) for v in vp_list if v["is_empty"]]
    pos_ids = [str(v["vp_id"]) for v in vp_list if not v["is_empty"]]
    all_ids = [str(v["vp_id"]) for v in vp_list]
    pred_lists = {vid: list(preds_by_vp.get(vid, [])) for vid in all_ids}

    fold_r25, fold_r50, fold_r75, fold_p25, fold_fp25, fold_fp50, fold_emp_fp, sel_thrs = (
        [], [], [], [], [], [], [], []
    )
    tot_tp25 = tot_fp25 = tot_gt = 0
    per_scene: dict[str, dict[str, Any]] = {}
    op_preds_by_vp: dict[str, list[dict[str, Any]]] = {}
    per_vp_stats: dict[str, dict[str, float]] = {}
    infeasible_folds = 0

    for held in POS_SCENES:
        cal_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] != held]
        ev_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] == held]
        if preselected_thresholds is not None and held in preselected_thresholds:
            thr = float(preselected_thresholds[held])
            feasible = thr < 1.005
        else:
            sel = _score_threshold_on_ids(cal_ids, gt_by_vp, pred_lists, fp_budget=fp_budget, iou_thr=0.25)
            thr = float(sel["threshold"])
            feasible = bool(sel["feasible_non_trivial"])
        sel_thrs.append(thr)
        if not feasible:
            infeasible_folds += 1

        ev_gts = [g for vid in ev_ids for g in gt_by_vp[vid]]
        ev_all = [p for vid in ev_ids for p in pred_lists[vid]]
        sar_ev = evaluate_sar_detection_suite(
            ev_gts, ev_all, ev_ids, confidence_threshold=thr, fp_budgets=(0.15, 0.25, 0.30, 0.35, 0.425)
        )
        op25 = sar_ev["operating_by_iou"]["iou25"]
        op50 = sar_ev["operating_by_iou"]["iou50"]
        op75 = sar_ev["operating_by_iou"]["iou75"]

        tp25_s = int(op25["tp"])
        fp25_s = int(op25["fp"])
        gt_s = len(ev_gts)
        tot_tp25 += tp25_s
        tot_fp25 += fp25_s
        tot_gt += gt_s

        fold_r25.append(float(op25["recall"]))
        fold_r50.append(float(op50["recall"]))
        fold_r75.append(float(op75["recall"]))
        fold_p25.append(float(op25["precision"]))
        fold_fp25.append(float(op25["fp_per_image"]))
        fold_fp50.append(float(op50["fp_per_image"]))

        efp = sum(1 for eid in empty_ids for p in pred_lists[eid] if p.confidence >= thr) / max(len(empty_ids), 1)
        fold_emp_fp.append(efp)

        per_scene[held] = {
            "n_vp": len(ev_ids),
            "n_gt": gt_s,
            "tp25": tp25_s,
            "fp25": fp25_s,
            "R25": round(float(op25["recall"]), 5),
            "R50": round(float(op50["recall"]), 5),
            "R75": round(float(op75["recall"]), 5),
            "P25": round(float(op25["precision"]), 5),
            "F1_25": round(float(op25["f1"]), 5),
            "FP25": round(float(op25["fp_per_image"]), 5),
            "AP25": round(float(sar_ev["ap_by_iou"]["AP25"]), 5),
            "AP50": round(float(sar_ev["ap_by_iou"]["AP50"]), 5),
            "AP75": round(float(sar_ev["ap_by_iou"]["AP75"]), 5),
            "cal_thr": round(thr, 6),
        }
        for vid in ev_ids:
            op_v = [{"box": list(p.box), "confidence": float(p.confidence)} for p in pred_lists[vid] if p.confidence >= thr]
            op_preds_by_vp[vid] = op_v
            ev_v = evaluate_sar_detection_suite(gt_by_vp[vid], pred_lists[vid], [vid], confidence_threshold=thr, fp_budgets=(0.425,))
            vop = ev_v["operating_by_iou"]["iou25"]
            per_vp_stats[vid] = {
                "scene": held,
                "R25": float(vop["recall"]),
                "FP25": float(vop["fp_per_image"]),
                "F1_25": float(vop["f1"]),
                "AP50": float(ev_v["ap_by_iou"]["AP50"]),
                "n_gt": float(len(gt_by_vp[vid])),
                "tp25": float(vop["tp"]),
                "fp25": float(vop["fp"]),
            }

    med_thr = float(np.median(sel_thrs))
    for eid in empty_ids:
        op_preds_by_vp[eid] = [{"box": list(p.box), "confidence": float(p.confidence)} for p in pred_lists[eid] if p.confidence >= med_thr]

    all_gts = [g for vid in all_ids for g in gt_by_vp[vid]]
    all_preds = [p for vid in all_ids for p in pred_lists[vid]]
    sar_pool = evaluate_sar_detection_suite(
        all_gts, all_preds, all_ids, confidence_threshold=med_thr, fp_budgets=(0.15, 0.25, 0.30, 0.35, 0.425)
    )
    froc75 = evaluate_froc_at_iou(all_gts, all_preds, all_ids, iou_threshold=0.75, fp_budgets=(0.425,))
    coco = sar_pool["coco_standard"]
    ap_iou = sar_pool["ap_by_iou"]
    p_op25 = sar_pool["operating_by_iou"]["iou25"]
    p_op50 = sar_pool["operating_by_iou"]["iou50"]
    f25 = sar_pool["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    f50 = sar_pool["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]
    f75 = froc75["recall_at_fp_budgets"]

    r25_micro = float(tot_tp25 / max(tot_gt, 1))
    r25_macro = float(np.mean(fold_r25))
    fp25_loso = float(tot_fp25 / max(len(pos_ids), 1))
    p25_micro = float(tot_tp25 / max(tot_tp25 + tot_fp25, 1))
    f1_25_micro = (2.0 * p25_micro * r25_micro / (p25_micro + r25_micro)) if (p25_micro + r25_micro) > 0 else 0.0

    f8_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] == "F8"]
    f10_ids = [str(v["vp_id"]) for v in vp_list if v["scene"] == "F10"]
    f8_fp = sum(len(op_preds_by_vp[i]) for i in f8_ids) / max(len(f8_ids), 1)
    f10_fp = sum(len(op_preds_by_vp[i]) for i in f10_ids) / max(len(f10_ids), 1)

    # Size-tertile recall breakdown on pooled GT areas (small / medium / large)
    all_areas = sorted(_box_area(g.box) for g in all_gts)
    q1, q2 = (float(np.percentile(all_areas, 33.33)), float(np.percentile(all_areas, 66.67))) if all_areas else (0.0, 0.0)
    size_tot = {"small": 0, "medium": 0, "large": 0}
    size_hit = {"small": 0, "medium": 0, "large": 0}
    for vid in pos_ids:
        hits, _ = _hit_map(gt_by_vp[vid], op_preds_by_vp[vid], iou_thr=0.25)
        for g in gt_by_vp[vid]:
            a = _box_area(g.box)
            bucket = "small" if a <= q1 else ("medium" if a <= q2 else "large")
            size_tot[bucket] += 1
            if int(g.annotation_id) in hits:
                size_hit[bucket] += 1

    # Decomposition vs baseline thermal MR-25 operating predictions
    decomp: dict[str, Any] = {}
    if baseline_op_preds is not None:
        rgb_only_rec = th_pres = th_lost = tp_rescued = fp_supp = fp_added = 0
        loc_imp = loc_deg = loc_same = 0
        base_fp_tot = cur_fp_tot = 0
        iou_deltas: list[float] = []
        for vid in pos_ids:
            gts = gt_by_vp[vid]
            hb, fb = _hit_map(gts, baseline_op_preds.get(vid, []), 0.25)
            hc, fc = _hit_map(gts, op_preds_by_vp.get(vid, []), 0.25)
            hr, _ = _hit_map(gts, rgb_op_preds.get(vid, []), 0.25) if rgb_op_preds is not None else ({}, 0)
            base_fp_tot += fb
            cur_fp_tot += fc
            if fc < fb:
                fp_supp += (fb - fc)
            elif fc > fb:
                fp_added += (fc - fb)
            for g in gts:
                aid = int(g.annotation_id)
                in_b, in_c, in_r = aid in hb, aid in hc, aid in hr
                if (not in_b) and in_c:
                    tp_rescued += 1
                    if in_r:
                        rgb_only_rec += 1
                if in_b and in_c:
                    th_pres += 1
                    di = hc[aid] - hb[aid]
                    iou_deltas.append(di)
                    if di > 0.02:
                        loc_imp += 1
                    elif di < -0.02:
                        loc_deg += 1
                    else:
                        loc_same += 1
                elif in_b and (not in_c):
                    th_lost += 1
        n_missed_b = max(tot_gt - (th_pres + th_lost), 1)
        decomp = {
            "tp_rescued_vs_A": int(tp_rescued),
            "rgb_only_recovered_vs_A": int(rgb_only_rec),
            "th_only_preserved_vs_A": int(th_pres),
            "th_lost_vs_A": int(th_lost),
            "tp_rescue_rate": round(tp_rescued / n_missed_b, 4),
            "fp_baseline_A": int(base_fp_tot),
            "fp_current": int(cur_fp_tot),
            "fp_net_delta": int(cur_fp_tot - base_fp_tot),
            "fp_suppressed_count": int(fp_supp),
            "fp_added_count": int(fp_added),
            "fp_suppression_rate": round((base_fp_tot - cur_fp_tot) / max(base_fp_tot, 1), 4),
            "loc_improved_gt_0p02": int(loc_imp),
            "loc_degraded_gt_0p02": int(loc_deg),
            "loc_unchanged": int(loc_same),
            "mean_iou_delta_vs_A": round(float(np.mean(iou_deltas)), 4) if iou_deltas else 0.0,
        }

    return {
        "LOSO_R25_micro": round(r25_micro, 5),
        "LOSO_R25_macro": round(r25_macro, 5),
        "LOSO_R50": round(float(np.mean(fold_r50)), 5),
        "LOSO_R75": round(float(np.mean(fold_r75)), 5),
        "LOSO_P25_micro": round(p25_micro, 5),
        "LOSO_P25_macro": round(float(np.mean(fold_p25)), 5),
        "LOSO_F1_25": round(f1_25_micro, 5),
        "LOSO_FP25": round(fp25_loso, 5),
        "LOSO_FP50": round(float(np.mean(fold_fp50)), 5),
        "empty_FP": round(float(np.mean(fold_emp_fp)), 5),
        "F8_FP": round(float(f8_fp), 4),
        "F10_FP": round(float(f10_fp), 4),
        "fp_budget_ok": bool(fp25_loso <= fp_budget + 1e-6),
        "infeasible_folds": int(infeasible_folds),
        "med_cal_thr": round(med_thr, 6),
        "AP": round(float(coco["AP"]), 5),
        "AP25": round(float(ap_iou["AP25"]), 5),
        "AP50": round(float(ap_iou["AP50"]), 5),
        "AP75": round(float(ap_iou["AP75"]), 5),
        "AR100": round(float(coco["AR@100"]), 5),
        "FROC25_0425": round(float(f25.get("0.425", 0.0)), 5),
        "FROC50_0425": round(float(f50.get("0.425", 0.0)), 5),
        "FROC75_0425": round(float(f75.get("0.425", 0.0)), 5),
        "mean_matched_iou25": round(float(p_op25.get("mean_matched_iou") or 0.0), 4),
        "ctr_err_px": round(float(p_op25.get("center_error_px_median") or 0.0), 3),
        "size_R25_small": round(size_hit["small"] / max(size_tot["small"], 1), 4),
        "size_R25_medium": round(size_hit["medium"] / max(size_tot["medium"], 1), 4),
        "size_R25_large": round(size_hit["large"] / max(size_tot["large"], 1), 4),
        "size_counts": size_tot,
        "per_scene": per_scene,
        "per_vp_stats": per_vp_stats,
        "op_preds": op_preds_by_vp,
        "sel_thresholds": {sc: round(float(t), 6) for sc, t in zip(POS_SCENES, sel_thrs)},
        "decomp": decomp,
    }


def compute_stage11_12a_holm_contrasts(
    eval_by_id: Mapping[str, Mapping[str, Any]],
    contrasts: Sequence[tuple[str, str, str, str]],
    *,
    n_resamples: int = 5000,
    seed: int = 20261210,
) -> list[dict[str, Any]]:
    """Run paired scene-level (n=6, exact sign-flip) and viewpoint-level (n=30) Holm tests.

    ``contrasts`` entries: ``(family, contrast_label, id_a, id_b)`` testing ``A - B``.
    """

    rows: list[dict[str, Any]] = []
    for family, label, id_a, id_b in contrasts:
        ea, eb = eval_by_id[id_a], eval_by_id[id_b]
        for metric in ("R25", "FP25", "AP50"):
            sa = [float(ea["per_scene"][sc][metric]) for sc in POS_SCENES]
            sb = [float(eb["per_scene"][sc][metric]) for sc in POS_SCENES]
            res_sc = paired_bootstrap_with_effect_size(
                sa, sb, n_resamples=n_resamples, seed=seed, unit_label="scene"
            )
            rows.append({
                "family": f"{family}_scene_{metric}",
                "level": "scene_n6",
                "contrast": label,
                "sys_a": id_a,
                "sys_b": id_b,
                "metric": metric,
                "n_units": res_sc["n_units"],
                "val_a": round(res_sc["val_a"], 5),
                "val_b": round(res_sc["val_b"], 5),
                "diff": round(res_sc["diff"], 5),
                "ci_low": round(res_sc["ci_low"], 5),
                "ci_high": round(res_sc["ci_high"], 5),
                "cohens_dz": round(res_sc["cohens_dz"], 4),
                "wins_a": res_sc["wins_a"],
                "ties": res_sc["ties"],
                "wins_b": res_sc["wins_b"],
                "p_raw": round(res_sc["p_raw"], 6),
                "p_exact_signflip": round(res_sc["p_exact_signflip"], 6) if res_sc["p_exact_signflip"] is not None else "",
            })

        vp_ids = sorted(set(ea["per_vp_stats"].keys()) & set(eb["per_vp_stats"].keys()))
        for metric in ("R25", "FP25", "F1_25"):
            va = [float(ea["per_vp_stats"][vid][metric]) for vid in vp_ids]
            vb = [float(eb["per_vp_stats"][vid][metric]) for vid in vp_ids]
            res_vp = paired_bootstrap_with_effect_size(
                va, vb, n_resamples=n_resamples, seed=seed, unit_label="viewpoint"
            )
            rows.append({
                "family": f"{family}_vp_{metric}",
                "level": "viewpoint_n30",
                "contrast": label,
                "sys_a": id_a,
                "sys_b": id_b,
                "metric": metric,
                "n_units": res_vp["n_units"],
                "val_a": round(res_vp["val_a"], 5),
                "val_b": round(res_vp["val_b"], 5),
                "diff": round(res_vp["diff"], 5),
                "ci_low": round(res_vp["ci_low"], 5),
                "ci_high": round(res_vp["ci_high"], 5),
                "cohens_dz": round(res_vp["cohens_dz"], 4),
                "wins_a": res_vp["wins_a"],
                "ties": res_vp["ties"],
                "wins_b": res_vp["wins_b"],
                "p_raw": round(res_vp["p_raw"], 6),
                "p_exact_signflip": "",
            })

    return apply_family_holm_correction(rows, family_key="family", p_key="p_raw", alpha=0.05)
